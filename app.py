from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import engine as eng

ROOT = Path(__file__).parent
CROPS = eng.CROPS
PROFILES = eng.PROFILES
LABELS = {"Nitrogen": "Nitrogen (N)", "Phosphorus": "Phosphorus (P)", "Potassium": "Potassium (K)",
          "Temperature": "Temperature (°C)", "Humidity": "Humidity (%)", "pH_Value": "Soil pH",
          "Rainfall": "Rainfall (mm)"}
GREEN, GREY = "#527B45", "#A9B0A4"

st.set_page_config(page_title="AgriEcon-DSS", page_icon="🌾", layout="wide")
st.markdown("""
<style>
.block-container{max-width:1400px;padding-top:1.5rem}
.hero{padding:1.2rem 1.5rem;border-radius:15px;background:linear-gradient(110deg,#eaf1e5,#f6f0e2);color:#243323;margin-bottom:1rem}
.hero h1{margin:0 0 .2rem 0}
[data-testid="stMetric"]{border:1px solid #dce4d7;border-radius:12px;padding:12px;background:#f8faf6}
</style>
<div class="hero"><h1>🌾 AgriEcon-DSS</h1><b>Agricultural Economic Decision Support System</b><br>
<span>IS254 research prototype · Soil suitability · Historical economics · Price-risk screening</span></div>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ loading
@st.cache_resource
def get_bundle():
    return eng.load_bundle(ROOT)


@st.cache_data
def get_data():
    return eng.load_tables(ROOT)


def inr(x):
    return "—" if pd.isna(x) else f"₹{x:,.0f}"


try:
    bundle = get_bundle()
    dataset, econ, risk = get_data()
except Exception as ex:  # missing / incompatible files: fail with a readable message
    st.error(f"Could not load the model or data files: {ex}")
    st.stop()

features = bundle["features"]
classes = [str(c).lower() for c in bundle["model"].classes_]
if set(classes) != set(econ.crop_id):
    st.error("Model crop classes and economic data do not match. Ranking stopped to prevent "
             "incompatible data integration.")
    st.stop()

# ------------------------------------------------------------ session state
tr = dataset[features]
PRESETS = {"Dataset median (all crops pooled)": tr.median().to_dict()}
for cid, g in dataset.groupby("_crop_normalized"):
    PRESETS[f"Typical {CROPS[cid]} conditions (Dataset A median)"] = g[features].median().to_dict()

for f in features:
    st.session_state.setdefault(f"in_{f}", float(tr[f].median()))
st.session_state.setdefault("run", None)


def apply_preset():
    vals = PRESETS[st.session_state["preset"]]
    for f in features:
        st.session_state[f"in_{f}"] = float(vals[f])


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("1. Input configuration")
    st.selectbox("Example soil/climate profile", list(PRESETS), key="preset", on_change=apply_preset,
                 help="Fills the inputs below with medians from Dataset A. Convenience only.")
    with st.form("inputs"):
        st.subheader("Soil and climate conditions")
        x = {}
        for f in features:
            lo, hi = float(tr[f].min()), float(tr[f].max())
            step = 1.0 if f in ("Nitrogen", "Phosphorus", "Potassium") else 0.1
            x[f] = st.number_input(LABELS[f], min_value=lo, max_value=hi, step=step, key=f"in_{f}",
                                   help=f"Observed Dataset A range: {lo:.2f} – {hi:.2f}")
        st.divider()
        area = st.number_input("Cultivation area (ha)", 0.1, 10000.0, 1.0, 0.1)
        budget = st.number_input("Total budget (INR)", 0.0, 1_000_000_000.0, 100000.0, 5000.0)
        st.subheader("Economic scenario")
        pshock = st.slider("Price change (%)", -30, 30, 0)
        cshock = st.slider("Cost change (%)", -30, 30, 0)
        submitted = st.form_submit_button("Run AgriEcon-DSS", type="primary", use_container_width=True)
    if submitted:  # persist the submitted inputs so later widget changes do not erase results
        st.session_state["run"] = dict(x=dict(x), area=float(area), budget=float(budget),
                                       pshock=pshock / 100, cshock=cshock / 100)

    st.divider()
    st.header("2. Decision preference")
    profile = st.selectbox("Risk profile", list(PROFILES), index=1)
    w = np.array(PROFILES[profile], dtype=float)
    if st.toggle("Customize weights", False):
        raw = [st.slider("Suitability weight", 0, 100, 40), st.slider("Profitability weight", 0, 100, 40),
               st.slider("Price-risk weight", 0, 100, 20)]
        if sum(raw) == 0:
            st.warning("All weights are zero; using the Balanced profile instead.")
        w = eng.normalize_weights(raw)
    st.caption(f"Normalized weights → Suitability **{w[0]:.0%}** · Profitability **{w[1]:.0%}** · "
               f"Price risk **{w[2]:.0%}** (sum = {w.sum():.2f})")
    k = st.slider("Top-K", 1, 5, 3)
    include_limited = st.checkbox("Include Banana despite limited cost comparability", False)

# --------------------------------------------------------------- run engine
run = st.session_state["run"]
res = feas = top = suit = None
if run:
    suit = eng.suitability_table(bundle, run["x"])
    res = eng.score_alternatives(econ, suit, run["area"], run["budget"], w, run["pshock"],
                                 run["cshock"], include_limited)
    feas = res[res.rankable]
    top = feas.head(k)

tabs = st.tabs(["Overview", "Top-K Recommendations", "Feasibility Analysis", "Comparative Analysis",
                "Price risk", "Sensitivity", "Methodology & limitations"])
t_over, t_rec, t_feas, t_eco, t_risk, t_sens, t_meth = tabs
need_run = "Set the inputs in the sidebar and click **Run AgriEcon-DSS** to populate this section."

# ------------------------------------------------------------------ overview
with t_over:
    st.caption(f"Deployable scope: {len(classes)} crops · {len(dataset):,} Dataset A observations · "
               "economic baseline 2020–2023 · price-risk proxy 2010–2024.")
    st.markdown(
        "**What this prototype does.** It ranks five crop alternatives by combining (1) Random Forest "
        "soil/climate suitability, (2) a *historical* economic baseline (price, yield, cost), and "
        "(3) a historical price-risk proxy, then screens them against a budget. The workflow is:")
    st.markdown("`Soil & climate inputs → RF suitability` + `Historical profit (scenario-adjusted)` + "
                "`Price-risk proxy` → `weighted score` → `budget / comparability screening` → `Top-K ranking`")
    st.warning("Research prototype — not field-validated and not agronomic or financial advice. "
               "See the *Methodology & limitations* tab before interpreting any result.")
    ov = econ[["crop", "n_years", "historical_year_min", "historical_year_max", "expected_price_inr_kg",
               "expected_yield_kg_ha", "expected_cost_inr_ha", "expected_profit_inr_ha", "risk_score",
               "cost_comparability"]].copy()
    ov.columns = ["Crop", "Years", "From", "To", "Mean price (INR/kg)", "Mean yield (kg/ha)",
                  "Mean cost (INR/ha)", "Baseline profit (INR/ha)", "Price-risk score (0–1)", "Cost comparability"]
    st.subheader("Available crop alternatives (historical baseline, not a forecast)")
    st.dataframe(ov.style.format({"Mean price (INR/kg)": "{:,.2f}", "Mean yield (kg/ha)": "{:,.0f}",
                                  "Mean cost (INR/ha)": "₹{:,.0f}", "Baseline profit (INR/ha)": "₹{:,.0f}",
                                  "Price-risk score (0–1)": "{:.3f}"}),
                 use_container_width=True, hide_index=True)
    st.caption("Banana's cost comes from a different source/geography (Cost A, Kerala) than the other "
               "crops (India-level A2+FL) and is therefore excluded from ranking by default.")

# ------------------------------------------------------------ recommendations
with t_rec:
    if not run:
        st.info(need_run)
    else:
        a, b, c, d = st.columns(4)
        a.metric("Alternatives", len(res)); b.metric("Rankable", len(feas))
        c.metric("Top-K returned", len(top)); d.metric("Budget", inr(run["budget"]))
        best_suit = res.sort_values("suitability", ascending=False).iloc[0]
        if best_suit.suitability < 0.5:
            st.warning(f"No crop reaches a model suitability of 0.5 (highest: {best_suit.crop}, "
                       f"{best_suit.suitability:.2f}). The inputs do not clearly resemble any of the five "
                       "crop profiles in Dataset A, so the suitability evidence is weak.")
        if not best_suit.rankable:
            st.warning(f"Highest model suitability is **{best_suit.crop}** ({best_suit.suitability:.2f}), but it "
                       f"is not rankable: {best_suit.reason.replace('Excluded: ', '').replace('Excluded by default: ', '')}.")
        if include_limited:
            st.warning("Banana is included despite its documented limited cost comparability. Profit "
                       "normalization now spans Banana's much larger value, which compresses the other crops "
                       "toward 0; interpret cross-crop economics cautiously.")
        if feas.empty:
            st.error("No alternative passes the budget and comparability screening. Increase the budget, "
                     "reduce the cultivation area, or review the Banana override.")
        else:
            if len(feas) < k:
                st.info(f"Only {len(feas)} alternative(s) pass screening, fewer than Top-K = {k}.")
            win = top.iloc[0]
            st.markdown(f"### Recommended alternative: {win.crop}")
            st.caption(f"Rank 1 · Decision score {win.decision_score:.3f} (0–1 scale {win.score_0_1:.3f}) · "
                       f"Scenario profit {inr(win.profit_ha)}/ha · Price-risk proxy {win.risk_score:.3f}")
            show = top[["rank", "crop", "suitability", "profit_ha", "roi_pct", "risk_score", "total_cost",
                        "decision_score", "score_0_1"]].copy()
            show["rank"] = show["rank"].astype(int)
            show.columns = ["Rank", "Crop", "Model suitability", "Scenario profit/ha (INR)", "ROI (%)",
                            "Price risk", "Total cost (INR)", "Decision score", "Score (0–1 scale)"]
            st.dataframe(show.style.format({"Model suitability": "{:.3f}", "Scenario profit/ha (INR)": "₹{:,.0f}",
                                            "ROI (%)": "{:.1f}", "Price risk": "{:.3f}",
                                            "Total cost (INR)": "₹{:,.0f}", "Decision score": "{:.3f}",
                                            "Score (0–1 scale)": "{:.3f}"}),
                         use_container_width=True, hide_index=True)
            ch = px.bar(top.sort_values("score_0_1"), x="score_0_1", y="crop", orientation="h",
                        labels={"score_0_1": "Score (0–1 scale = decision score + risk weight)", "crop": ""},
                        title="Top-K scores", color_discrete_sequence=[GREEN])
            ch.update_layout(xaxis_range=[0, 1], height=120 + 60 * len(top), margin=dict(l=0, r=10, t=40, b=0))
            st.plotly_chart(ch, use_container_width=True)

            st.subheader("Explanation: why these rankings?")
            for _, r in top.iterrows():
                with st.expander(f"#{int(r['rank'])} · {r['crop']}", expanded=(r["rank"] == 1)):
                    q1, q2, q3 = st.columns(3)
                    q1.metric("Suitability contribution", f"+{r.suitability_contribution:.3f}")
                    q2.metric("Profit contribution", f"+{r.profit_contribution:.3f}")
                    q3.metric("Price-risk penalty", f"−{r.risk_penalty:.3f}" if r.risk_penalty >= 5e-4 else "0.000")
                    st.write(f"Decision score = {w[0]:.2f} × {r.suitability:.3f} + {w[1]:.2f} × {r.profit_norm:.3f} "
                             f"− {w[2]:.2f} × {r.risk_norm:.3f} = **{r.decision_score:.3f}**")
                    drivers = {"suitability": r.suitability_contribution, "profitability": r.profit_contribution}
                    main = max(drivers, key=drivers.get)
                    st.caption(f"Largest positive driver: {main}. Profit is normalized across comparable crops "
                               "(0 = lowest, 1 = highest), so it shows relative, not absolute, profitability. "
                               "Historical baseline; not a guarantee of field performance.")
            export = eng.build_export(top, run, w, include_limited)
            st.download_button("Download Top-K CSV", export.to_csv(index=False).encode("utf-8-sig"),
                               "agriecon_top_k.csv", "text/csv")

# --------------------------------------------------------------- feasibility
with t_feas:
    if not run:
        st.info(need_run)
    else:
        st.subheader("Constraint and feasibility screening")
        v = res[["crop", "suitability", "scenario_cost", "total_cost", "cost_comparability",
                 "budget_ok", "comparable_ok", "rankable", "reason"]].copy()
        v.columns = ["Crop", "Model suitability", "Scenario cost/ha (INR)", "Total cost (INR)",
                     "Cost comparability", "Within budget", "Comparable cost", "Rankable", "Screening result"]
        st.dataframe(v.style.format({"Model suitability": "{:.3f}", "Scenario cost/ha (INR)": "₹{:,.0f}",
                                     "Total cost (INR)": "₹{:,.0f}"}), use_container_width=True, hide_index=True)
        st.caption("Budget check: scenario cost per hectare × cultivation area ≤ total budget. "
                   "The budget covers production cost only (no land, labour beyond the cost definition, or financing).")
        st.subheader("Input profile submitted")
        st.json({LABELS[f]: round(float(run["x"][f]), 3) for f in features})
        st.subheader("Model suitability by crop")
        sp = suit.assign(crop=suit.crop_id.map(CROPS)).sort_values("suitability")
        fig = px.bar(sp, x="suitability", y="crop", orientation="h", color_discrete_sequence=[GREEN],
                     labels={"suitability": "Random Forest class probability", "crop": ""})
        fig.update_layout(xaxis_range=[0, 1], height=300, margin=dict(l=0, r=10, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Random Forest probabilities are uncalibrated vote shares and are typically close to 0 or 1.")

# ----------------------------------------------------------- economic compare
with t_eco:
    if not run:
        st.info(need_run)
    else:
        st.subheader("Scenario economics per hectare")
        st.caption("Revenue = historical yield × scenario price · Profit = revenue − scenario cost · "
                   "ROI = profit ÷ cost × 100. All inputs are historical means (2020–2023), not forecasts.")
        show_lim = st.checkbox("Show crops with limited cost comparability (Banana) in charts", include_limited)
        base = res if show_lim else res[~res.limited_cost]
        long = base.melt(id_vars="crop", value_vars=["revenue_ha", "scenario_cost", "profit_ha"],
                         var_name="Measure", value_name="INR/ha")
        long["Measure"] = long.Measure.map({"revenue_ha": "Revenue", "scenario_cost": "Cost", "profit_ha": "Profit"})
        fig = px.bar(long, x="crop", y="INR/ha", color="Measure", barmode="group",
                     color_discrete_map={"Revenue": "#8FB07F", "Cost": GREY, "Profit": GREEN},
                     labels={"crop": ""})
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)
        tbl = res[["crop", "scenario_price", "expected_yield_kg_ha", "scenario_cost", "revenue_ha", "profit_ha",
                   "roi_pct", "total_cost", "limited_cost"]].copy()
        tbl.columns = ["Crop", "Price (INR/kg)", "Yield (kg/ha)", "Cost (INR/ha)", "Revenue (INR/ha)",
                       "Profit (INR/ha)", "ROI (%)", "Total cost (INR)", "Limited cost comparability"]
        st.dataframe(tbl.style.format({"Price (INR/kg)": "{:,.2f}", "Yield (kg/ha)": "{:,.0f}",
                     "Cost (INR/ha)": "₹{:,.0f}", "Revenue (INR/ha)": "₹{:,.0f}", "Profit (INR/ha)": "₹{:,.0f}",
                     "ROI (%)": "{:.1f}", "Total cost (INR)": "₹{:,.0f}"}), use_container_width=True, hide_index=True)

        st.subheader("Pairwise comparison")
        if len(feas) < 2:
            st.info("At least two rankable alternatives are required.")
        else:
            opts = feas.crop_id.tolist()
            c1, c2 = st.columns(2)
            ca = c1.selectbox("Alternative A", opts, index=0, format_func=CROPS.get, key="pair_a")
            cb = c2.selectbox("Alternative B", opts, index=1, format_func=CROPS.get, key="pair_b")
            if ca == cb:
                st.warning("Choose two different crops.")
            else:
                ra, rb = feas[feas.crop_id == ca].iloc[0], feas[feas.crop_id == cb].iloc[0]
                comp = pd.DataFrame({
                    "Criterion": ["Suitability", "Profit/ha (INR)", "ROI (%)", "Price-risk score",
                                  "Total cost (INR)", "Decision score"],
                    CROPS[ca]: [ra.suitability, ra.profit_ha, ra.roi_pct, ra.risk_score, ra.total_cost, ra.decision_score],
                    CROPS[cb]: [rb.suitability, rb.profit_ha, rb.roi_pct, rb.risk_score, rb.total_cost, rb.decision_score]})
                st.dataframe(comp.style.format({CROPS[ca]: "{:,.3f}", CROPS[cb]: "{:,.3f}"}),
                             use_container_width=True, hide_index=True)
                contrib = pd.DataFrame({
                    "Criterion": ["Suitability contribution", "Profit contribution", "Price-risk penalty"],
                    CROPS[ca]: [ra.suitability_contribution, ra.profit_contribution, -ra.risk_penalty],
                    CROPS[cb]: [rb.suitability_contribution, rb.profit_contribution, -rb.risk_penalty]})
                cl = contrib.melt(id_vars="Criterion", var_name="Crop", value_name="Contribution")
                fig = px.bar(cl, x="Criterion", y="Contribution", color="Crop", barmode="group",
                             color_discrete_sequence=[GREEN, "#C9A227"], labels={"Criterion": ""})
                fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Contribution to each crop's decision score; the price-risk penalty is shown as a negative value.")

# ---------------------------------------------------------------- price risk
with t_risk:
    st.subheader("Price-risk indicator")
    st.markdown(
        "**What it is:** a historical **FAOSTAT producer-price-index proxy** (2010–2024, 14 annual changes). "
        "The score is the *downside deviation* of annual index changes, min-max normalized across the five "
        "target crops (**0 = lowest risk, 1 = highest risk**).  \n"
        "**What it is not:** a farm-level price forecast, a yield-risk or weather-risk measure, or an absolute "
        "risk level — a score of 1.0 means 'highest among these five crops', not 'extremely risky'.")
    rk = risk.assign(crop=risk.crop_id.map(CROPS)).sort_values("risk_score", ascending=False)
    fig = px.bar(rk, x="crop", y="risk_score", color_discrete_sequence=[GREEN],
                 labels={"risk_score": "Price-risk score (0–1)", "crop": ""})
    fig.update_layout(yaxis_range=[0, 1], height=320, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)
    rt = rk[["crop", "risk_score", "downside_deviation_pct", "price_return_volatility_pct", "worst_annual_return_pct",
             "max_drawdown_pct", "negative_year_frequency_pct", "cagr_pct", "risk_source"]].copy()
    rt.columns = ["Crop", "Risk score (0–1)", "Downside deviation (%)", "Volatility (%)", "Worst annual change (%)",
                  "Max drawdown (%)", "Years with decline (%)", "Index CAGR (%)", "Source"]
    st.dataframe(rt.style.format({c: "{:.2f}" for c in rt.columns if c not in ("Crop", "Source")}),
                 use_container_width=True, hide_index=True)
    st.caption("Differences between Rice, Maize and Chickpea are small in absolute terms (downside deviation "
               "≈1.2–1.3 %), and min-max scaling stretches them across 0–1. Rice, Maize and Chickpea also share an "
               "identical worst annual change and drawdown; this should be confirmed against the original price series.")

# --------------------------------------------------------------- sensitivity
with t_sens:
    if not run:
        st.info(need_run)
    elif feas.empty:
        st.info("No rankable alternatives to analyse.")
    else:
        st.subheader("A. Weight sensitivity")
        sens = eng.weight_sensitivity(res, w)
        fig = px.bar(sens, x="crop", y="first_place_pct", color_discrete_sequence=[GREEN],
                     labels={"first_place_pct": "First-place frequency (%)", "crop": ""})
        fig.update_layout(yaxis_range=[0, 100], height=300, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("500 deterministic simulations (seed 42): each weight is independently perturbed by ±20 % and "
                   "renormalized. A ranking-robustness diagnostic, not a probability of real-world success.")
        st.subheader("B. Price × cost scenario sensitivity")
        grid = eng.shock_grid(econ, suit, run["area"], run["budget"], w, include_limited)
        piv = grid.pivot(index="price_shock", columns="cost_shock", values="top_crop").sort_index(ascending=False)
        piv.index = [f"Price {i:+d}%" for i in piv.index]
        piv.columns = [f"Cost {c:+d}%" for c in piv.columns]
        st.dataframe(piv, use_container_width=True)
        st.caption("Rank-1 crop for each combination of price and cost change (current weights, budget and area).")

# --------------------------------------------------------------- methodology
with t_meth:
    st.subheader("Decision method")
    st.latex(r"\text{Score}_i = w_s\,S_i + w_p\,P_i - w_r\,R_i,\qquad w_s+w_p+w_r = 1")
    st.markdown(
        "- **S** – Random Forest class probability (7 features: N, P, K, temperature, humidity, pH, rainfall).\n"
        "- **P** – scenario profit per hectare, min-max normalized across *comparable* crops (Banana excluded from "
        "the reference group unless the override is enabled).\n"
        "- **R** – price-risk score (0–1), already normalized across the five crops; higher = riskier = larger penalty.\n"
        "- The *0–1 scale* shown in charts is `score + w_r`; it is a constant shift and never changes the ranking.\n"
        "- Ties are broken by decision score, then model suitability, then crop name.")
    st.latex(r"\text{Revenue/ha}=\text{Yield}\times\text{Price},\quad \text{Profit/ha}=\text{Revenue/ha}-\text{Cost/ha},"
             r"\quad \text{ROI}=\tfrac{\text{Profit/ha}}{\text{Cost/ha}}\times 100,\quad \text{Total cost}=\text{Cost/ha}\times\text{Area}")
    st.subheader("Data lineage")
    st.markdown(
        "- **Dataset A** (500 rows, 100 per crop): soil/climate records used by the supplied Random Forest.\n"
        "- **Economic baseline**: historical means 2020–2023 (4 years) of price, yield and cost per crop.\n"
        "- **Price risk**: FAOSTAT producer-price index 2010–2024.\n"
        "- Economic values are *historical baselines*; they do **not** change with the soil/climate inputs.")
    st.subheader("Limitations and data-quality notes")
    st.markdown(
        "1. **Suitability** is an uncalibrated model probability, not proof of biological feasibility. No evaluation "
        "metrics are bundled with this package, so no accuracy is claimed here.\n"
        "2. **Economic baseline** rests on only four annual observations per crop.\n"
        "3. **Min-max normalization** stretches small differences: non-Banana profits differ by about ₹3,400/ha "
        "yet map to the full 0–1 range.\n"
        "4. **Banana** cost comes from a different source/geography (Cost A, Kerala). The project files also list "
        "three different Banana costs (see table below) — excluded from ranking by default for this reason.\n"
        "5. **Price risk** is a producer-price-index proxy, relative among five crops only.\n"
        "6. **Weights** are user preferences, not empirically elicited.\n"
        "7. **No region or time-horizon input.** The economic data are India-level historical means for "
        "2020–2023 (Banana: Kerala); the app does not model region-specific or future-season conditions.\n"
        "8. Price-risk scores do **not** change with the price/cost scenario sliders: they are fixed historical values.\n"
        "9. Not field-validated; for academic demonstration only.")
    bq = econ[["crop", "expected_cost_inr_ha", "cost_file_avg_inr_ha", "quality_file_avg_cost_inr_ha"]].copy()
    bq.columns = ["Crop", "Baseline file (INR/ha)", "Cost-comparability file (INR/ha)", "Economic-quality file (INR/ha)"]
    st.caption("Cost per hectare as recorded in three project files (used by the app: first column).")
    st.dataframe(bq.style.format({c: "₹{:,.0f}" for c in bq.columns if c != "Crop"}),
                 use_container_width=True, hide_index=True)

st.caption("AgriEcon-DSS · IS254 research prototype")
