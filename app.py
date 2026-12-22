"""
Retention dashboard: who to contact, what it is worth, and how much to trust the model.

Run from the project root:   streamlit run app/app.py
Everything on the page recalculates from the assumptions in the sidebar. The churn probabilities are
fixed (out-of-fold, calibrated); CLV, segments, costs and expected value are recomputed live.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import economics as eco  # noqa: E402
from clv import compute_clv, compute_value_if_saved, estimate_baseline_hazard  # noqa: E402
from config import CLV_CONFIG  # noqa: E402
from explain import customer_contributions, fit_scoring_models, top_reasons, variable_contributions  # noqa: E402
from features import all_features  # noqa: E402
from pipeline import OUT_DIR, base_frame  # noqa: E402

st.set_page_config(page_title="Retention planner", page_icon=None, layout="wide")

# ----------------------------------------------------------------------------- look & feel
INK, TEAL, PLUM, GREY = "#12263A", "#0E7C86", "#A62C5C", "#8A98A5"
QCOLOR = {
    "High Value / High Risk": PLUM,
    "Low Value / High Risk": "#D79AB3",
    "High Value / Low Risk": TEAL,
    "Low Value / Low Risk": "#9CC7CB",
}
st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; max-width: 1280px;}
      h1, h2, h3 {letter-spacing: -0.01em;}
      .headline {font-size: 1.45rem; line-height: 1.5; font-weight: 500; margin: .2rem 0 1.1rem 0; max-width: 62rem;}
      .headline b {font-weight: 700;}
      .loss {color: #A62C5C;}
      [data-testid="stMetricValue"] {font-size: 1.7rem;}
      .stTabs [data-baseweb="tab"] {font-size: 1rem; padding: .6rem 1rem;}
      .note {color: #5B6B78; font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def style(fig, h=420):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(color=INK, size=13), legend=dict(orientation="h", y=-0.2),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def money(x, d=0):
    return f"-${abs(x):,.{d}f}" if x < 0 else f"${x:,.{d}f}"


# ----------------------------------------------------------------------------- cached data / models
@st.cache_data(show_spinner="Scoring customers (first run only)...")
def load_base():
    return base_frame(include_id=True)


@st.cache_resource(show_spinner="Fitting scoring model...")
def load_models(_df):
    cal, lr = fit_scoring_models(_df)
    contrib = variable_contributions(lr, _df, _df)
    reasons = top_reasons(contrib, _df)
    return cal, lr, contrib, reasons


def read_json(name):
    p = OUT_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def make_frame(_base, a_key):
    a = json.loads(a_key)
    return eco.build_frame(_base, _base["p_cal"].values, a)


@st.cache_data(show_spinner="Running sensitivity grid...")
def make_grid(_base, a_key, save_rates, offer_scales):
    return eco.sensitivity_grid(_base, _base["p_cal"].values, json.loads(a_key), list(save_rates), list(offer_scales))


@st.cache_data(show_spinner="Running CLV sensitivity...")
def make_clv_sens(_base, a_key):
    return eco.clv_sensitivity(_base, _base["p_cal"].values, json.loads(a_key))


base = load_base()
cal_model, lr_model, contrib_all, reasons_all = load_models(base)
model_eval = read_json("model_eval.json")
model_cmp = read_json("model_comparison.json")

# ----------------------------------------------------------------------------- sidebar: assumptions
D = eco.default_assumptions()
DEF = {
    "outreach_pct": int(round(D["outreach_pct"] * 100)), "save_rate": int(round(D["save_rate"] * 100)),
    "contact_cost": float(D["contact_cost"]), "policy": "Top customers by risk",
    "o_hvhr": float(D["offer_costs"]["High Value / High Risk"]), "o_hvlr": float(D["offer_costs"]["High Value / Low Risk"]),
    "o_lvhr": float(D["offer_costs"]["Low Value / High Risk"]), "o_lvlr": float(D["offer_costs"]["Low Value / Low Risk"]),
    "horizon": int(D["horizon"]), "margin": int(round(D["gross_margin"] * 100)),
    "servicing": float(D["servicing_cost"]), "disc": int(round(D["annual_discount_rate"] * 100)),
}
for k, v in DEF.items():
    st.session_state.setdefault(k, v)


def reset():
    for k, v in DEF.items():
        st.session_state[k] = v


with st.sidebar:
    st.header("Assumptions")
    st.caption("Every figure on the page recalculates from these. The model's risk scores stay fixed; the money does not.")
    st.subheader("Who to contact")
    st.radio("Contact list", ["Top customers by risk", "Top customers by expected value"], key="policy",
             help="Risk: simple rule, contact the riskiest customers. Expected value: rank by (risk x value at stake) minus cost.")
    st.slider("Outreach capacity (% of customers)", 5, 50, key="outreach_pct", step=1,
              help="How many customers the team can contact, as a share of all customers.")
    st.subheader("Cost and effect of a contact")
    st.slider("Save rate (%)", 1, 60, key="save_rate",
              help="Of customers who would have churned, the share a contact keeps. This is an ASSUMPTION until a holdout test measures it.")
    st.number_input("Contact cost ($)", 0.0, 200.0, key="contact_cost", step=1.0)
    with st.expander("Offer cost per customer ($)"):
        st.number_input("High value / high risk", 0.0, 500.0, key="o_hvhr", step=5.0)
        st.number_input("High value / low risk", 0.0, 500.0, key="o_hvlr", step=5.0)
        st.number_input("Low value / high risk", 0.0, 500.0, key="o_lvhr", step=5.0)
        st.number_input("Low value / low risk", 0.0, 500.0, key="o_lvlr", step=5.0)
    with st.expander("Customer value (CLV) assumptions"):
        st.slider("Horizon (months)", 6, 60, key="horizon")
        st.slider("Gross margin (%)", 30, 95, key="margin")
        st.number_input("Servicing cost per month ($)", 0.0, 60.0, key="servicing", step=1.0)
        st.slider("Annual discount rate (%)", 0, 25, key="disc")
    st.button("Reset to defaults", on_click=reset)
    st.caption("Currency is assumed to be USD; the dataset does not state one.")

S = st.session_state
A = eco.default_assumptions()
A.update(
    outreach_pct=S.outreach_pct / 100, save_rate=S.save_rate / 100, contact_cost=S.contact_cost,
    horizon=S.horizon, gross_margin=S.margin / 100, servicing_cost=S.servicing, annual_discount_rate=S.disc / 100,
    offer_costs={"High Value / High Risk": S.o_hvhr, "High Value / Low Risk": S.o_hvlr,
                 "Low Value / High Risk": S.o_lvhr, "Low Value / Low Risk": S.o_lvlr},
)
A_KEY = json.dumps(A, sort_keys=True)
df = make_frame(base, A_KEY).copy()
K = df.attrs["capacity_n"]

if S.policy == "Top customers by risk":
    df["in_list"] = df["high_risk"]
else:
    df["in_list"] = (df["ev"].rank(method="first", ascending=False) <= K) & (df["ev"] > 0)
res = eco.evaluate_list(df, df["in_list"], A)

# ----------------------------------------------------------------------------- header
st.title("Retention planner")
verb = "return" if res["net_value"] >= 0 else "lose"
cls = "" if res["net_value"] >= 0 else "loss"
roi_str = "N/A" if (res["roi"] is None or np.isnan(res["roi"])) else f'{res["roi"]:.0%}'
be_val = res["breakeven_save_rate"]
be_str = "unreachable" if (be_val is None or not np.isfinite(be_val)) else f"{be_val:.1%}"
st.markdown(
    f'<div class="headline">Contacting <b>{res["customers"]:,}</b> customers costs <b>{money(res["spend"])}</b> and is expected to '
    f'<span class="{cls}"><b>{verb} {money(abs(res["net_value"]))}</b></span> net '
    f'(ROI {roi_str}). It pays for itself if the contact saves at least <b>{be_str}</b> of customers who would '
    f'have churned; you assumed <b>{A["save_rate"]:.0%}</b>.</div>',
    unsafe_allow_html=True,
)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers contacted", f'{res["customers"]:,}', f'{res["customers"] / len(df):.0%} of base', delta_color="off")
c2.metric("Expected saves", f'{res["expected_saves"]:,.0f}')
c3.metric("Expected net value", money(res["net_value"]))
c4.metric("Churners in the list (actual)", f'{res["share_of_all_churners_captured"]:.0%} of all',
          f'{res["actual_churn_rate_in_list"]:.0%} of the list left', delta_color="off",
          help="Uses the real Churn labels in the data: a check on the ranking, independent of the assumed save rate.")
st.caption(f'Check against actual labels: with the same save rate, net value would be {money(res["net_value_label_based"])}. '
           "Offline data: the contact list includes customers who had already left, so this validates the ranking, not a live campaign.")

tabs = st.tabs(["Campaign", "Segments", "Customers", "Score a customer", "Model quality", "Sensitivity", "Playbook and caveats"])

# ----------------------------------------------------------------------------- tab 1: campaign
with tabs[0]:
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("How many customers are worth contacting?")
        pc_ev, pc_rk = eco.profit_curve(df, "ev"), eco.profit_curve(df, "p")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pc_ev["contacted"], y=pc_ev["cum_net"], name="Ranked by expected value", line=dict(color=TEAL, width=3)))
        fig.add_trace(go.Scatter(x=pc_rk["contacted"], y=pc_rk["cum_net"], name="Ranked by risk", line=dict(color=INK, width=2, dash="dot")))
        fig.add_vline(x=K, line_dash="dash", line_color=GREY, annotation_text=f"capacity {K:,}", annotation_position="top")
        io = int(pc_ev["cum_net"].idxmax())
        fig.add_trace(go.Scatter(x=[pc_ev["contacted"][io]], y=[pc_ev["cum_net"][io]], mode="markers", name="Best size (no capacity limit)",
                                 marker=dict(color=PLUM, size=11)))
        fig.add_hline(y=0, line_color=INK, line_width=1)
        fig.update_xaxes(title="Customers contacted, best first"); fig.update_yaxes(title="Cumulative expected net value ($)")
        st.plotly_chart(style(fig, 430), width="stretch")
        k_ev = min(K, int((df["ev"] > 0).sum()))
        ev_at_cap = float(pc_ev["cum_net"].iloc[k_ev - 1]) if k_ev > 0 else 0.0
        rk_at_cap = float(pc_rk["cum_net"].iloc[K - 1]) if K > 0 else 0.0
        ev_note = f"{money(ev_at_cap)} by expected value ({k_ev:,} positive-EV contacts)" if k_ev < K else f"{money(ev_at_cap)} by expected value"
        st.caption(f'Without a capacity limit, the best size is {int(pc_ev["contacted"][io]):,} customers for {money(pc_ev["cum_net"][io])}. '
                   f'At your capacity of {K:,}: {ev_note} vs {money(rk_at_cap)} by risk alone.')
    with right:
        st.subheader("Net value by quadrant if contacted")
        qe = eco.quadrant_economics(df, A)
        fig = go.Figure(go.Bar(
            x=qe["Net value"], y=qe["Quadrant"], orientation="h", marker_color=[QCOLOR[q] for q in qe["Quadrant"]],
            text=[money(v) for v in qe["Net value"]], textposition="outside"))
        fig.update_yaxes(autorange="reversed"); fig.update_xaxes(title="Expected net value ($)")
        st.plotly_chart(style(fig, 430), width="stretch")
        st.caption("Low-risk, low-value customers lose money as a save target at almost any save rate: treat them as a growth segment.")

    st.subheader("Contact rules compared")
    pol = eco.policy_table(df, A)
    show = pol[["customers", "spend", "net_value", "roi", "breakeven_save_rate", "share_of_all_churners_captured", "net_value_label_based"]].reset_index()
    show.columns = ["Rule", "Customers", "Spend", "Expected net value", "ROI", "Break-even save rate", "Share of churners reached", "Net value using actual labels"]
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "Customers": st.column_config.NumberColumn(format="%d"), "Spend": st.column_config.NumberColumn(format="$%.0f"),
        "Expected net value": st.column_config.NumberColumn(format="$%.0f"), "ROI": st.column_config.NumberColumn(format="percent"),
        "Break-even save rate": st.column_config.NumberColumn(format="percent"),
        "Share of churners reached": st.column_config.NumberColumn(format="percent"),
        "Net value using actual labels": st.column_config.NumberColumn(format="$%.0f")})
    st.caption("Ranking by expected value earns more than ranking by risk at the same capacity, but it relies on cheap offers saving as many "
               "customers as personal calls. Test that before relying on it.")

# ----------------------------------------------------------------------------- tab 2: segments
with tabs[1]:
    st.subheader("Value against risk")
    fig = go.Figure()
    for q in eco.QUADRANTS:
        s = df[df["quadrant"] == q]
        fig.add_trace(go.Scattergl(x=s["p"], y=s["clv"], mode="markers", name=f"{q} ({len(s):,})", marker=dict(color=QCOLOR[q], size=5, opacity=0.65)))
    cut = df.loc[df["high_risk"], "p"].min()
    fig.add_vline(x=cut, line_dash="dash", line_color=INK, annotation_text=f"risk cut-off {cut:.2f}")
    fig.add_hline(y=df["clv"].median(), line_dash="dash", line_color=INK, annotation_text=f'median CLV {money(df["clv"].median())}')
    fig.update_xaxes(title="Churn probability (calibrated)"); fig.update_yaxes(title="Customer lifetime value ($)")
    st.plotly_chart(style(fig, 480), width="stretch")
    st.caption("Value and risk are not independent: CLV is computed from the risk score, so riskier customers have lower CLV by construction.")
    q = df.groupby("quadrant").agg(Customers=("p", "size"), Share=("p", lambda s: len(s) / len(df)), MeanCLV=("clv", "mean"), MeanRisk=("p", "mean"),
                                   ActualChurn=("Churn", "mean"), CLV=("clv", "sum"), MonthlyCharges=("MonthlyCharges", "mean"), Tenure=("tenure", "mean")).reindex(eco.QUADRANTS).reset_index()
    q.columns = ["Quadrant", "Customers", "Share of base", "Mean CLV", "Mean predicted risk", "Actual churn rate", "Total CLV", "Mean monthly charge", "Mean tenure (months)"]
    st.dataframe(q, hide_index=True, width="stretch", column_config={
        "Share of base": st.column_config.NumberColumn(format="percent"), "Mean CLV": st.column_config.NumberColumn(format="$%.0f"),
        "Mean predicted risk": st.column_config.NumberColumn(format="percent"), "Actual churn rate": st.column_config.NumberColumn(format="percent"),
        "Total CLV": st.column_config.NumberColumn(format="$%.0f"), "Mean monthly charge": st.column_config.NumberColumn(format="$%.2f"),
        "Mean tenure (months)": st.column_config.NumberColumn(format="%.1f")})

# ----------------------------------------------------------------------------- tab 3: customers
with tabs[2]:
    st.subheader("Contact list")
    f1, f2, f3, f4 = st.columns(4)
    only_list = f1.checkbox("Only customers in the contact list", value=True)
    quads = f2.multiselect("Quadrant", eco.QUADRANTS, default=eco.QUADRANTS)
    contracts = f3.multiselect("Contract", sorted(df["Contract"].unique()), default=sorted(df["Contract"].unique()))
    rmin, rmax = f4.slider("Churn probability", 0.0, 1.0, (0.0, 1.0), 0.01)
    t = df.assign(customerID=base["customerID"], reasons=reasons_all)
    m = t["quadrant"].isin(quads) & t["Contract"].isin(contracts) & t["p"].between(rmin, rmax)
    if only_list:
        m &= t["in_list"]
    t = t[m].sort_values("ev", ascending=False)
    out = t[["customerID", "quadrant", "p", "clv", "v_saved", "cost", "ev", "reasons", "Contract", "tenure", "MonthlyCharges", "Churn"]].copy()
    out["Churn"] = out["Churn"].map({1: "yes", 0: "no"})
    out.columns = ["Customer", "Quadrant", "Churn probability", "CLV", "Value if saved", "Cost to contact", "Expected net value",
                   "Main risk drivers", "Contract", "Tenure", "Monthly charge", "Already left (data label)"]
    st.write(f"{len(out):,} customers shown, sorted by expected net value.")
    st.dataframe(out, hide_index=True, width="stretch", height=430, column_config={
        "Churn probability": st.column_config.ProgressColumn(format="percent", min_value=0.0, max_value=1.0),
        "CLV": st.column_config.NumberColumn(format="$%.0f"), "Value if saved": st.column_config.NumberColumn(format="$%.0f"),
        "Cost to contact": st.column_config.NumberColumn(format="$%.0f"), "Expected net value": st.column_config.NumberColumn(format="$%.0f"),
        "Monthly charge": st.column_config.NumberColumn(format="$%.2f")})
    st.download_button("Download this list (CSV)", out.to_csv(index=False).encode(), "contact_list.csv", "text/csv")
    st.caption("Risk drivers come from the model's coefficients relative to an average customer. They describe what the model sees, not what causes churn.")

# ----------------------------------------------------------------------------- tab 4: score a customer
with tabs[3]:
    st.subheader("Score a customer")
    st.caption("Enter a customer profile. The calibrated model gives churn probability; the sidebar assumptions give value and expected return.")
    ref = base.iloc[0]
    yn = ["Yes", "No"]; yni = ["Yes", "No", "No internet service"]
    with st.form("score"):
        a1, a2, a3 = st.columns(3)
        contract = a1.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        internet = a1.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        pay = a1.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        paperless = a1.selectbox("Paperless billing", yn)
        tenure = a2.slider("Tenure (months)", 0, 72, 4)
        monthly = a2.slider("Monthly charge ($)", 18.0, 120.0, 85.0, 0.5)
        tech = a2.selectbox("Tech support", yni, index=1)
        security = a2.selectbox("Online security", yni, index=1)
        backup = a2.selectbox("Online backup", yni, index=1)
        protect = a2.selectbox("Device protection", yni, index=1)
        stv = a3.selectbox("Streaming TV", yni, index=1)
        smov = a3.selectbox("Streaming movies", yni, index=1)
        phone = a3.selectbox("Phone service", yn)
        lines = a3.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        senior = a3.selectbox("Senior citizen", [0, 1])
        partner = a3.selectbox("Has partner", yn, index=1)
        dep = a3.selectbox("Has dependents", yn, index=1)
        gender = a3.selectbox("Gender", ["Male", "Female"])
        go_btn = st.form_submit_button("Score customer", type="primary")
    # Enforce dataset structural constraints so the one-hot encoder never sees impossible combinations
    auto_notes = []
    if internet == "No":
        if any(x != "No internet service" for x in (tech, security, backup, protect, stv, smov)):
            auto_notes.append("Internet add-ons set to 'No internet service' because Internet service is 'No'.")
        tech = security = backup = protect = stv = smov = "No internet service"
    if phone == "No":
        if lines != "No phone service":
            auto_notes.append("Multiple lines set to 'No phone service' because Phone service is 'No'.")
        lines = "No phone service"
    if auto_notes:
        st.info(" ".join(auto_notes))

    row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": int(senior), "Partner": partner, "Dependents": dep, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": lines, "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup, "DeviceProtection": protect,
        "TechSupport": tech, "StreamingTV": stv, "StreamingMovies": smov, "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": pay, "MonthlyCharges": monthly, "TotalCharges": round(tenure * monthly, 2)}])
    p_new = float(cal_model.predict_proba(row[all_features])[:, 1][0])
    h0 = estimate_baseline_hazard(df)
    h0_eff = float(np.clip(h0 * A["hazard_scale"], CLV_CONFIG["hazard_clip_min"], CLV_CONFIG["hazard_clip_max"]))
    hz = np.clip(h0 * A["hazard_scale"] * p_new / df["p"].mean(), CLV_CONFIG["hazard_clip_min"], CLV_CONFIG["hazard_clip_max"])
    args = (A["horizon"], A["gross_margin"], A["servicing_cost"], A["annual_discount_rate"])
    clv_new = float(compute_clv(row, np.array([hz]), *args)[0])
    v_new = float(compute_value_if_saved(row, h0_eff, *args)[0])
    is_hr = p_new >= df.loc[df["high_risk"], "p"].min()
    is_hv = clv_new >= df["clv"].median()
    quad = ("High" if is_hv else "Low") + " Value / " + ("High" if is_hr else "Low") + " Risk"
    cost_new = A["contact_cost"] + A["offer_costs"][quad] * A["offer_scale"]
    ev_new = p_new * A["save_rate"] * v_new - cost_new
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Churn probability", f"{p_new:.0%}", f"{(df['p'] < p_new).mean():.0%} of customers are lower risk", delta_color="off")
    r2.metric("Customer value (CLV)", money(clv_new))
    r3.metric("Quadrant", quad)
    r4.metric("Expected net value of contacting", money(ev_new))
    action = {"High Value / High Risk": "Personal outreach with a premium offer.", "Low Value / High Risk": "Low-cost automated save attempt.",
              "High Value / Low Risk": "No save offer; keep with loyalty perks.", "Low Value / Low Risk": "No save offer; try cross-selling add-ons."}[quad]
    st.markdown(f"**Suggested action:** {action} " + ("Contacting is expected to pay off." if ev_new > 0 else "Contacting is not expected to pay off at these assumptions."))
    cx = variable_contributions(lr_model, base, row)
    cd = customer_contributions(cx.iloc[0], row.iloc[0]).iloc[::-1]
    fig = go.Figure(go.Bar(x=cd["contribution"], y=cd["driver"], orientation="h", marker_color=[PLUM if v > 0 else TEAL for v in cd["contribution"]]))
    fig.update_xaxes(title="Effect on churn log-odds vs an average customer (right = higher risk)")
    st.plotly_chart(style(fig, 360), width="stretch")

# ----------------------------------------------------------------------------- tab 5: model quality
with tabs[4]:
    st.subheader("How good is the risk score?")
    y = df["Churn"].values
    p = df["p"].values
    m1, m2, m3 = st.columns(3)
    m1.metric("ROC-AUC (out-of-fold, all customers)", f"{roc_auc_score(y, p):.3f}")
    ft = (model_cmp or {}).get("final_test")
    if ft:
        m2.metric("Held-out test ROC-AUC", f'{ft["roc_auc"]:.3f}')
        m3.metric("Test Brier score (calibrated)", f'{ft["brier"]:.3f}', help="Lower is better; the uncalibrated model scores worse.")
    g1, g2 = st.columns(2)
    with g1:
        fpr, tpr, _ = roc_curve(y, p)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name="Model", line=dict(color=TEAL, width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(color=GREY, dash="dot")))
        fig.update_xaxes(title="False positive rate"); fig.update_yaxes(title="True positive rate")
        st.plotly_chart(style(fig.update_layout(title="ROC curve"), 380), width="stretch")
    with g2:
        fig = go.Figure()
        for col, nm, c in [("p_cal", "Calibrated", TEAL), ("p_uncal", "Class-weighted, uncalibrated", PLUM)]:
            pt, pp = calibration_curve(y, base[col].values, n_bins=10, strategy="quantile")
            fig.add_trace(go.Scatter(x=pp, y=pt, mode="lines+markers", name=nm, line=dict(color=c, width=2)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Perfect", line=dict(color=GREY, dash="dot")))
        fig.update_xaxes(title="Predicted probability"); fig.update_yaxes(title="Actual churn rate")
        st.plotly_chart(style(fig.update_layout(title="Calibration"), 380), width="stretch")
        st.caption("Class weighting boosts recall but inflates probabilities. Calibration fixes that, which matters because expected value multiplies by the probability.")
    g3, g4 = st.columns(2)
    with g3:
        gt = eco.gains_table(df)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=gt["decile"], y=gt["actual_rate"], name="Actual churn rate", marker_color=PLUM))
        fig.add_trace(go.Scatter(x=gt["decile"], y=gt["mean_p"], name="Mean predicted", mode="lines+markers", line=dict(color=INK, width=2)))
        fig.update_xaxes(title="Risk decile (1 = riskiest)", dtick=1); fig.update_yaxes(title="Churn rate", tickformat=".0%")
        st.plotly_chart(style(fig.update_layout(title="Predicted vs actual by risk decile"), 380), width="stretch")
    with g4:
        thr = st.slider("Probability cut-off for the confusion matrix", 0.05, 0.95, 0.50, 0.05)
        pred = p >= thr
        tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
        fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
        cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["Actually stayed", "Actually churned"], columns=["Predicted stay", "Predicted churn"])
        st.dataframe(cm, width="stretch")
        st.write(f"Precision {tp / max(tp + fp, 1):.1%} | Recall {tp / max(tp + fn, 1):.1%} | Contacts {tp + fp:,}")
        st.caption("A false positive wastes a contact; a false negative loses a customer who could have been saved. Pick the cut-off by cost, not by 0.5.")
    if model_cmp:
        st.subheader("Model comparison (5-fold CV on the training set)")
        rows = [{"Model": k, "ROC-AUC": v["roc_auc"][0], "ROC-AUC std": v["roc_auc"][1], "Recall": v["recall"][0], "Precision": v["precision"][0]}
                for k, v in model_cmp["cv_models"].items()]
        st.dataframe(pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["ROC-AUC", "ROC-AUC std", "Recall", "Precision"]})
        st.caption(f'ROC-AUC differences are within fold-to-fold noise, so the simplest, most explainable model is used: {model_cmp["chosen_model"]}.')
    if model_eval:
        st.subheader("Held-out test set")
        tm = pd.DataFrame(model_eval["test_metrics"]).T
        st.dataframe(tm, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.3f") for c in tm.columns})

# ----------------------------------------------------------------------------- tab 6: sensitivity
with tabs[5]:
    st.subheader("What if the assumptions are wrong?")
    sr = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30); osc = (0.5, 1.0, 1.5, 2.0)
    grid = make_grid(base, A_KEY, sr, osc)
    z = grid.values
    fig = go.Figure(go.Heatmap(z=z, x=[f"{c:.1f}x" for c in grid.columns], y=[f"{r:.0%}" for r in grid.index], colorscale=[[0, PLUM], [0.5, "#FFFFFF"], [1, TEAL]],
                               zmid=0, text=[[money(v) for v in r] for r in z], texttemplate="%{text}", showscale=False))
    fig.update_xaxes(title="Offer cost vs your assumption"); fig.update_yaxes(title="Save rate", autorange="reversed")
    st.plotly_chart(style(fig.update_layout(title="Net value of the risk-ranked contact list"), 400), width="stretch")
    st.caption("Plum cells lose money. The grid always uses the risk-ranked list at your capacity.")
    cs = make_clv_sens(base, A_KEY)
    tor = cs.groupby("Parameter")["Change vs base (%)"].agg(["min", "max"]).assign(span=lambda d: d["max"] - d["min"]).sort_values("span")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=tor.index, x=tor["max"], orientation="h", name="High end of range", marker_color=TEAL))
    fig.add_trace(go.Bar(y=tor.index, x=tor["min"], orientation="h", name="Low end of range", marker_color=PLUM))
    fig.update_layout(barmode="overlay"); fig.update_xaxes(title="Change in mean CLV vs your current assumptions (%)")
    st.plotly_chart(style(fig.update_layout(title="Which assumption moves customer value most?"), 380), width="stretch")
    st.caption("Margin, horizon and the hazard scale dominate; the discount rate barely matters. Servicing cost decides how many low-priced plans show negative CLV.")

# ----------------------------------------------------------------------------- tab 7: playbook
with tabs[6]:
    st.subheader("Retention playbook")
    qe = eco.quadrant_economics(df, A)
    rows = []
    for _, r in qe.iterrows():
        s = eco.PLAYBOOK_SPEC[r["Quadrant"]]
        rows.append({"Quadrant": r["Quadrant"], "Customers": int(r["Customers"]), "Action": s["action"], "Channel": s["channel"], "Offer": s["offer"],
                     "Owner": s["owner"], "Cost per customer": A["contact_cost"] + r["Offer cost"], "Expected net value if contacted": r["Net value"],
                     "Break-even save rate": r["Break-even save rate"], "Success metric": s["metric"], "Review": s["cadence"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Cost per customer": st.column_config.NumberColumn(format="$%.0f"), "Expected net value if contacted": st.column_config.NumberColumn(format="$%.0f"),
        "Break-even save rate": st.column_config.NumberColumn(format="percent")})
    st.subheader("Prove the save rate before scaling")
    st.markdown(
        "A churn score ranks risk. It does not show that an offer prevents churn. Run a **randomised holdout**: contact a random half of the list, "
        "leave the other half alone, and compare 90-day churn. Continue if the treated group churns significantly less **and** measured ROI is above zero; "
        "pivot if it churns less but ROI is not positive; stop if there is no significant difference.")
    ec = read_json("economics.json")
    if ec:
        pw = pd.DataFrame(ec["power"])[["Effect to detect", "n per arm", "Total n", "Fits in list?"]]
        st.dataframe(pw, hide_index=True, width="stretch")
        st.caption("Sample sizes for 80% power at 5% significance. The baseline churn rate is a snapshot proxy, to be replaced by the observed holdout rate.")
    st.subheader("Limits of this analysis")
    st.markdown(
        "- The **save rate, offer costs, contact cost and servicing cost are assumptions**, not observations.\n"
        "- The data is a **single snapshot**: no dates, so no out-of-time test. `tenure` and `TotalCharges` partly encode the outcome for customers who left.\n"
        "- CLV is derived from the risk score, so **value and risk are not independent**.\n"
        "- Customers who had already left are in the list here; in production only active customers would be scored.\n"
        "- A churn model predicts risk, not certainty, and not the effect of an intervention.")
