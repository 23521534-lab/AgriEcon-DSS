from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).parent
CROPS = {"banana":"Banana", "chickpea":"Chickpea", "maize":"Maize", "pigeonpea":"Pigeonpea", "rice":"Rice"}
LABELS = {"Nitrogen":"Nitrogen (N)", "Phosphorus":"Phosphorus (P)", "Potassium":"Potassium (K)",
          "Temperature":"Temperature (°C)", "Humidity":"Humidity (%)", "pH_Value":"Soil pH", "Rainfall":"Rainfall (mm)"}
PROFILES = {
    "Risk-averse": (0.40, 0.20, 0.40),
    "Balanced": (0.40, 0.40, 0.20),
    "Risk-seeking": (0.40, 0.50, 0.10),
}

st.set_page_config(page_title="AgriEcon-DSS", page_icon="🌾", layout="wide")
st.markdown("""
<style>
.block-container{max-width:1400px;padding-top:1.5rem}
.hero{padding:1.3rem 1.5rem;border-radius:15px;background:linear-gradient(110deg,#eaf1e5,#f6f0e2);color:#243323;margin-bottom:1rem}
[data-testid="stMetric"]{border:1px solid #dce4d7;border-radius:12px;padding:12px;background:#f8faf6}
</style>
<div class="hero"><h1>🌾 AgriEcon-DSS</h1><b>Agricultural Economic Decision Support System</b><br>
<span>Research prototype · Soil suitability · Historical economics · Price-risk screening</span></div>
""", unsafe_allow_html=True)

@st.cache_resource
def get_bundle():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(ROOT/"models"/"suitability_random_forest_5crops.joblib")

@st.cache_data
def get_data():
    d = pd.read_csv(ROOT/"data"/"dataset_a_5crops.csv")
    e = pd.read_csv(ROOT/"data"/"economic_baseline_5crops.csv")
    r = pd.read_csv(ROOT/"data"/"price_risk_5crops.csv")
    q = pd.read_csv(ROOT/"data"/"economic_quality_5crops.csv")
    c = pd.read_csv(ROOT/"data"/"cost_comparability_5crops.csv")
    for x in (e,r,q,c): x["crop_id"] = x["crop_id"].astype(str).str.lower()
    e = e.merge(r[["crop_id","risk_measure","risk_period","risk_interpretation"]],on="crop_id",validate="one_to_one")
    e = e.merge(q[["crop_id","economic_quality_flag","economic_quality_note"]],on="crop_id",validate="one_to_one")
    e = e.merge(c[["crop_id","cost_definition","cost_geography","comparability_note"]],on="crop_id",validate="one_to_one")
    e["crop"] = e.crop_id.map(CROPS)
    return d,e

def norm(s):
    lo,hi=float(s.min()),float(s.max())
    return pd.Series(0.5,index=s.index) if np.isclose(lo,hi) else (s-lo)/(hi-lo)

def inr(x):
    return "—" if pd.isna(x) else f"₹{x:,.0f}"

def run_engine(bundle, d, e, x, area, budget, w, pshock, cshock, include_banana):
    model=bundle["model"]; features=bundle["features"]
    probs=model.predict_proba(pd.DataFrame([[x[f] for f in features]],columns=features))[0]
    pred=pd.DataFrame({"crop_id":[str(c).lower() for c in model.classes_],"suitability":probs})
    t=e.merge(pred,on="crop_id",validate="one_to_one").copy()
    t["scenario_price"]=t.expected_price_inr_kg*(1+pshock)
    t["scenario_cost"]=t.expected_cost_inr_ha*(1+cshock)
    t["revenue_ha"]=t.expected_yield_kg_ha*t.scenario_price
    t["profit_ha"]=t.revenue_ha-t.scenario_cost
    t["roi_pct"]=100*t.profit_ha/t.scenario_cost
    t["total_cost"]=t.scenario_cost*area
    t["limited_cost"]=t.cost_comparability.astype(str).str.upper().isin(["LIMITED","PARTIAL"])
    profit_reference = t.loc[~t.limited_cost, "profit_ha"] if not include_banana else t["profit_ha"]
    pmin, pmax = float(profit_reference.min()), float(profit_reference.max())
    if np.isclose(pmin, pmax):
        t["profit_norm"] = 0.5
    else:
        t["profit_norm"] = ((t.profit_ha - pmin) / (pmax - pmin)).clip(0, 1)
    t["risk_norm"]=t.risk_score.clip(0,1)
    ws,wp,wr=w
    t["suitability_contribution"]=ws*t.suitability
    t["profit_contribution"]=wp*t.profit_norm
    t["risk_penalty"]=wr*t.risk_norm
    t["decision_score"]=t.suitability_contribution+t.profit_contribution-t.risk_penalty
    t["display_score"]=(t.decision_score+wr).clip(0,1)
    t["feasible"]=(t.total_cost<=budget)
    if not include_banana: t.loc[t.limited_cost,"feasible"]=False
    t["reason"]=np.where(t.total_cost>budget,"Excluded: estimated total cost exceeds budget",
                  np.where(t.limited_cost & (not include_banana),"Excluded: limited cost comparability; review required","Passed current screening"))
    t=t.sort_values(["feasible","decision_score"],ascending=[False,False]).reset_index(drop=True)
    t["rank"]=np.nan
    idx=t.index[t.feasible]
    if len(idx): t.loc[idx,"rank"]=np.arange(1,len(idx)+1)
    return t

bundle=get_bundle()
dataset,econ=get_data()
features=bundle["features"]
classes=[str(c).lower() for c in bundle["model"].classes_]
if set(classes)!=set(econ.crop_id):
    st.error("Model crop classes and economic data do not match. Ranking stopped to prevent incompatible data integration.")
    st.stop()

st.caption(f"Deployable data scope: {len(classes)} crops · {len(dataset):,} Dataset A observations · economic baseline 2020–2023 · price-risk proxy 2010–2024.")
with st.expander("Scope and limitations — read before interpreting results"):
    st.markdown("""
    - The available Random Forest predicts five crop classes: Banana, Chickpea, Maize, Pigeonpea and Rice.
    - Model probabilities are relative suitability evidence, not proof of biological feasibility.
    - Economic yield is a historical baseline, not a user-specific yield prediction. Soil inputs do not currently alter economic yield.
    - Price risk is a historical FAOSTAT producer-price-index proxy, not a farm-level forecast.
    - Banana has a documented limited cost-comparability issue due to different cost source/geography. It is excluded from ranking by default.
    - This research prototype has not been field-validated and is not professional agronomic or financial advice.
    """)

with st.sidebar:
    st.header("1. Input Configuration")
    tr=dataset[features]
    defaults=tr.median(numeric_only=True).to_dict()
    with st.form("inputs"):
        st.subheader("Soil and climate conditions")
        x={}
        for f in features:
            lo,hi=float(tr[f].min()),float(tr[f].max())
            step=1.0 if f in ["Nitrogen","Phosphorus","Potassium"] else 0.1
            x[f]=st.number_input(LABELS[f],min_value=lo,max_value=hi,value=float(defaults[f]),step=step,
                                 help=f"Observed training range: {lo:.2f}–{hi:.2f}")
        st.divider()
        area=st.number_input("Cultivation area (ha)",0.1,10000.0,1.0,0.1)
        budget=st.number_input("Total budget (INR)",0.0,1_000_000_000.0,100000.0,5000.0)
        st.subheader("Economic scenario")
        pshock=st.slider("Price change (%)",-30,30,0)/100
        cshock=st.slider("Cost change (%)",-30,30,0)/100
        submitted=st.form_submit_button("Run AgriEcon-DSS",type="primary",use_container_width=True)
    st.divider()
    st.header("2. Decision Preference")
    profile=st.selectbox("Risk profile",list(PROFILES),index=1)
    w=list(PROFILES[profile])
    custom=st.toggle("Customize weights",False)
    if custom:
        raw=[st.slider("Suitability weight",0,100,40),st.slider("Profitability weight",0,100,40),st.slider("Price-risk weight",0,100,20)]
        w=[v/sum(raw) for v in raw] if sum(raw)>0 else list(PROFILES["Balanced"])
    st.write({"Suitability":f"{w[0]:.0%}","Profitability":f"{w[1]:.0%}","Price risk":f"{w[2]:.0%}"})
    k=st.slider("Top-K",1,5,3)
    include_banana=st.checkbox("Include Banana despite limited cost comparability",False)

if not submitted:
    st.info("Set the farm and soil/climate inputs in the sidebar, then click **Run AgriEcon-DSS**.")
    overview=econ[["crop","n_years","historical_year_min","historical_year_max","expected_price_inr_kg","expected_yield_kg_ha","expected_cost_inr_ha","expected_profit_inr_ha","risk_score","cost_comparability"]].copy()
    overview.columns=["Crop","Years","From","To","Price (INR/kg)","Historical yield (kg/ha)","Cost (INR/ha)","Baseline profit (INR/ha)","Price risk","Cost comparability"]
    st.subheader("Available crop alternatives")
    st.dataframe(overview,use_container_width=True,hide_index=True)
    st.stop()

res=run_engine(bundle,dataset,econ,x,float(area),float(budget),w,pshock,cshock,include_banana)
feas=res[res.feasible].sort_values("decision_score",ascending=False).copy()
top=feas.head(k)
if include_banana and res.limited_cost.any():
    st.warning("Banana is included despite the documented limited cost-comparability issue. Interpret cross-crop economic comparisons cautiously.")

a,b,c,d=st.columns(4)
a.metric("Alternatives",len(res)); b.metric("Feasible",len(feas)); c.metric("Top-K returned",len(top)); d.metric("Budget",inr(budget))
if feas.empty:
    st.error("No alternatives pass the current budget and comparability screening. Increase the budget or review the Banana option.")
else:
    winner=top.iloc[0]
    st.markdown(f"### Recommended alternative: {winner.crop}")
    st.caption(f"Rank 1 · Score {winner.display_score:.3f} · Scenario profit {inr(winner.profit_ha)}/ha · Price-risk proxy {winner.risk_score:.3f}")

t1,t2,t3,t4=st.tabs(["Top-K Recommendations","Feasibility & Explanation","Comparative Analysis","Sensitivity Analysis"])
with t1:
    st.subheader("Ranked alternatives")
    if feas.empty: st.info("No feasible alternatives.")
    else:
        show=top[["rank","crop","suitability","profit_ha","roi_pct","risk_score","total_cost","display_score"]].copy()
        show.columns=["Rank","Crop","Model suitability","Scenario profit/ha (INR)","ROI (%)","Price risk","Total cost (INR)","Decision score"]
        st.dataframe(show.style.format({"Model suitability":"{:.3f}","Scenario profit/ha (INR)":"₹{:,.0f}","ROI (%)":"{:.1f}","Price risk":"{:.3f}","Total cost (INR)":"₹{:,.0f}","Decision score":"{:.3f}"}),use_container_width=True,hide_index=True)
        chart=px.bar(top.sort_values("decision_score"),x="display_score",y="crop",orientation="h",
                     labels={"display_score":"Display score (0–1)","crop":"Crop"},title="Top-K decision scores")
        st.plotly_chart(chart,use_container_width=True)
        st.subheader("Recommendation explanations")
        for _,r in top.iterrows():
            with st.expander(f"#{int(r['rank'])} · {r['crop']}"):
                q1,q2,q3=st.columns(3)
                q1.metric("Suitability contribution",f"+{r.suitability_contribution:.3f}")
                q2.metric("Profit contribution",f"+{r.profit_contribution:.3f}")
                q3.metric("Risk penalty",f"−{r.risk_penalty:.3f}")
                st.write(f"Score = {w[0]:.2f} × {r.suitability:.3f} + {w[1]:.2f} × {r.profit_norm:.3f} − {w[2]:.2f} × {r.risk_norm:.3f} = {r.decision_score:.3f}.")
                st.caption("Historical economic baseline; model-based screening only, not a guarantee of field performance.")
        st.download_button("Download Top-K CSV",top.to_csv(index=False).encode("utf-8-sig"),"agriecon_top_k.csv","text/csv")

with t2:
    st.subheader("Constraint and feasibility screening")
    view=res[["crop","suitability","scenario_cost","total_cost","cost_comparability","feasible","reason"]].copy()
    view.columns=["Crop","Model suitability","Scenario cost/ha (INR)","Total cost (INR)","Cost comparability","Rankable","Screening explanation"]
    st.dataframe(view.style.format({"Model suitability":"{:.3f}","Scenario cost/ha (INR)":"₹{:,.0f}","Total cost (INR)":"₹{:,.0f}"}),use_container_width=True,hide_index=True)
    st.subheader("Input profile")
    st.json({LABELS[f]:round(float(x[f]),3) for f in features})
    st.caption("Budget check = scenario cost per hectare × cultivation area. Banana is not rankable by default because its cost data have limited comparability.")

with t3:
    st.subheader("Pairwise comparison")
    if len(feas)<2: st.info("At least two feasible alternatives are required.")
    else:
        opts=feas.crop_id.tolist()
        ca=st.selectbox("Alternative A",opts,index=0,format_func=lambda z:CROPS[z])
        cb=st.selectbox("Alternative B",opts,index=1,format_func=lambda z:CROPS[z])
        if ca==cb: st.warning("Choose two different crops.")
        else:
            ra=feas[feas.crop_id==ca].iloc[0]; rb=feas[feas.crop_id==cb].iloc[0]
            comp=pd.DataFrame({"Criterion":["Suitability","Profit/ha (INR)","ROI (%)","Price-risk score","Total cost (INR)","Decision score"],
                CROPS[ca]:[ra.suitability,ra.profit_ha,ra.roi_pct,ra.risk_score,ra.total_cost,ra.decision_score],
                CROPS[cb]:[rb.suitability,rb.profit_ha,rb.roi_pct,rb.risk_score,rb.total_cost,rb.decision_score]})
            st.dataframe(comp,use_container_width=True,hide_index=True)
            contrib=pd.DataFrame({"Criterion":["Suitability contribution","Profit contribution","Risk penalty"],
                CROPS[ca]:[ra.suitability_contribution,ra.profit_contribution,-ra.risk_penalty],
                CROPS[cb]:[rb.suitability_contribution,rb.profit_contribution,-rb.risk_penalty]})
            st.bar_chart(contrib.set_index("Criterion"))

with t4:
    st.subheader("Weight sensitivity analysis")
    if feas.empty: st.info("No feasible alternatives.")
    else:
        rng=np.random.default_rng(42); counts={z:0 for z in feas.crop_id}
        base=np.array(w)
        for _ in range(500):
            ww=np.maximum(.001,base*rng.uniform(.8,1.2,3)); ww=ww/ww.sum()
            scores=ww[0]*feas.suitability.to_numpy()+ww[1]*feas.profit_norm.to_numpy()-ww[2]*feas.risk_norm.to_numpy()
            counts[feas.iloc[int(np.argmax(scores))].crop_id]+=1
        sens=pd.DataFrame({"Crop":[CROPS[z] for z in counts],"First-place frequency (%)":[v/5 for v in counts.values()]})
        sens=sens.sort_values("First-place frequency (%)",ascending=False)
        st.bar_chart(sens.set_index("Crop"))
        st.caption("500 deterministic simulations (seed 42); each weight is independently perturbed by ±20% then renormalized. This is a ranking-robustness diagnostic, not a probability of real-world success.")

st.divider()
with st.expander("Data sources, assumptions and limitations"):
    st.markdown("""
    - Dataset A: processed five-crop training data and supplied Random Forest model.
    - Dataset B: historical economic baseline (2020–2023).
    - Price risk: FAOSTAT producer-price-index proxy (2010–2024).
    - Suitability output is a model class probability, not field-validated biological feasibility.
    - Yield is a historical baseline and does not change with the entered soil/climate values.
    - Banana cost source/geography differs from other crops; it is excluded by default.
    - Weights are user-selected preferences; they are not empirically elicited.
    - Research prototype only; not field validated.
    """)
st.caption("AgriEcon-DSS · IS254 research prototype")
