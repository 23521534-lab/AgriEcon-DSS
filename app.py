from pathlib import Path
import numpy as np, pandas as pd, plotly.express as px, streamlit as st
import engine as eng
ROOT=Path(__file__).parent
LABELS={'N':'Nitrogen (N)','P':'Phosphorus (P)','K':'Potassium (K)','temperature':'Temperature (°C)','humidity':'Humidity (%)','ph':'Soil pH','rainfall':'Rainfall (mm)'}
CROPS=eng.CROP_LABELS
st.set_page_config(page_title='AgriEcon-DSS',page_icon='🌾',layout='wide')
st.markdown('''<style>.block-container{max-width:1450px;padding-top:1.2rem}.hero{padding:1.25rem 1.5rem;border-radius:14px;background:linear-gradient(110deg,#eaf1e5,#f6f0e2);color:#243323;margin-bottom:1rem}.hero h1{margin:0}.note{padding:.8rem 1rem;border-left:4px solid #d5a84b;background:#fbf7eb;border-radius:6px}</style><div class="hero"><h1>🌾 AgriEcon-DSS</h1><b>Agricultural Economic Decision Support System</b><br><span>IS254 · Conditional research prototype · Agronomic screening + historical economics + price-risk analysis</span></div>''',unsafe_allow_html=True)
@st.cache_resource
def bundle(): return eng.load_bundle(ROOT)
@st.cache_data
def tables(): return eng.load_tables(ROOT)
try:
    B=bundle(); ECON,REF,RISK=tables(); CFG=__import__('json').loads((ROOT/'config/suitability_config.json').read_text())
except Exception as e:
    st.error(f'Model/data loading failed: {e}'); st.stop()
features=B['classifier']['features']; bounds=B['classifier']['training_bounds']
with st.sidebar:
    st.header('1 · Agronomic input')
    st.caption('Enter all seven features. Ranges below come from the supplied model training metadata.')
    defaults={'N':40.722,'P':67.167,'K':79.444,'temperature':18.916,'humidity':16.794,'ph':7.399,'rainfall':78.500}
    with st.form('run_form'):
        x={}
        for f in features:
            lo,hi=bounds[f]; d=min(max(defaults.get(f,(lo+hi)/2),lo),hi)
            step=1.0 if f in ['N','P','K'] else .1
            x[f]=st.number_input(LABELS[f],min_value=float(lo),max_value=float(hi),value=float(d),step=step,format='%.4f' if f in ['temperature','humidity','ph','rainfall'] else '%.2f',help=f'Model training range: {lo:.4f}–{hi:.4f}')
        st.divider(); area=st.number_input('Cultivation area (ha)',min_value=.1,max_value=10000.,value=1.,step=.1)
        budget=st.number_input('Total budget (INR)',min_value=0.,max_value=1e9,value=40000.,step=1000.)
        st.subheader('Economic scenario'); ps=st.slider('Reference price change (%)',-30,30,0); cs=st.slider('Reference cost change (%)',-30,30,0)
        submitted=st.form_submit_button('Run AgriEcon-DSS',type='primary',use_container_width=True)
    st.divider(); st.header('2 · Decision preference')
    pname=st.selectbox('Risk profile',list(eng.PROFILES),index=1)
    weights=np.array(eng.PROFILES[pname],dtype=float)
    if st.toggle('Customize weights',False):
        raw=[st.slider('Suitability weight',0,100,40),st.slider('Profitability weight',0,100,40),st.slider('Price-risk weight',0,100,20)]
        weights=np.array(raw,dtype=float)/(sum(raw) or 1)
    st.caption(f'Weights: S {weights[0]:.0%} · P {weights[1]:.0%} · R {weights[2]:.0%}')
    k=st.slider('Top-K',1,7,3)
if 'result' not in st.session_state: st.session_state.result=None
if submitted:
    try:
        st.session_state.result=eng.score_alternatives(B,ECON,REF,x,area,budget,dict(zip(['w_s','w_p','w_r'],weights.tolist())),ps/100,cs/100,k)
        st.session_state.run_inputs={'x':x,'area':area,'budget':budget,'ps':ps,'cs':cs,'profile':pname,'weights':weights.tolist(),'k':k}
    except Exception as e: st.error(f'Unable to run decision pipeline: {e}')
r=st.session_state.result
st.markdown('<div class="note"><b>Research limitation:</b> This is a conditional research prototype, not a field-validated crop recommendation system. Historical economic values are proxies; the agronomic thresholds are exploratory. NPK units and rainfall period require verification.</div>',unsafe_allow_html=True)
tabs=st.tabs(['Overview','Exploratory Top-K','Feasibility & ML','Economic comparison','Price risk & sensitivity','Methodology'])
with tabs[0]:
    c1,c2,c3=st.columns(3); c1.metric('Target crops',7);c2.metric('ML classes',len(B['classifier']['encoder'].classes_));c3.metric('Economic history','6 years')
    st.subheader('Seven target crop alternatives')
    v=ECON[['crop_id','n_years','historical_yield','reference_price','reference_cost','baseline_profit','price_cv']].copy();v['crop']=v.crop_id.map(CROPS)
    v=v[['crop','n_years','historical_yield','reference_price','reference_cost','baseline_profit','price_cv']]
    v.columns=['Crop','Years','Historical yield (kg/ha)','Reference price (INR/kg)','Reference cost (INR/ha)','Baseline profit (INR/ha)','Price CV']
    st.dataframe(v,use_container_width=True,hide_index=True)
    st.caption('Economic reference values are six-year historical baselines supplied in the decision-model design package; they are not forward forecasts.')
    st.markdown('**Pipeline**: 7-feature input → 22-class LightGBM candidate mass → crop-wise compatibility (Ledoit-Wolf / Mahalanobis) → HC01–HC04 → M3 normalization → weighted MCDA → Top-K.')
with tabs[1]:
    if r is None: st.info('Enter the inputs in the sidebar and click Run AgriEcon-DSS.')
    else:
        m=r['metadata']; a,b,c=st.columns(3);a.metric('Candidate mass',f"{m['candidate_mass']:.4f}" if m['candidate_mass'] is not None else 'PENDING');b.metric('Feasible alternatives',int(r['candidates'].feasibility_status.eq('FEASIBLE').sum()));c.metric('Top-K returned',len(r['top_k']))
        if len(r['top_k']):
            st.warning('This is an exploratory research ranking only. All candidates remain PENDING under HC02/HC04; none is approved as FEASIBLE.')
            t=r['top_k'].copy();t['crop']=t.crop_id.map(CROPS);st.dataframe(t[['rank','crop','suitability_score','estimated_profit','price_cv','decision_score','display_score_01']],use_container_width=True,hide_index=True)
            fig=px.bar(t,x='crop_id',y='decision_score',color='decision_score',title='Exploratory decision score (not validated recommendation)');st.plotly_chart(fig,use_container_width=True)
            st.download_button('Download Top-K CSV',t.to_csv(index=False).encode(),file_name='agriecon_top_k.csv',mime='text/csv')
        else: st.warning('No exploratory candidate is available under the current input and budget. This does not imply a validated feasibility decision.')
        st.caption('Exploratory ranking only. HC02/HC04 remain PENDING; config records fixture_only=true, ranking_ready=false, decision_engine_ready=false and field_validated=false. Do not interpret this as approved crop advice.')
with tabs[2]:
    if r is None: st.info('Run the model to inspect candidate mass, crop compatibility and hard constraints.')
    else:
        st.subheader('ML evidence by crop');s=r['suitability'].copy();s['Crop']=s.crop_id.map(CROPS)
        st.metric('Candidate mass across 7 target classes',f"{r['metadata']['candidate_mass']:.4f}" if r['metadata']['candidate_mass'] is not None else 'PENDING')
        st.dataframe(s[['Crop','class_probability','compatibility_score','compatibility_gate','class_gate','hybrid_gate']],use_container_width=True,hide_index=True)
        st.caption('Class probability is LightGBM label evidence. Compatibility score is the separate crop-profile conformity score; neither is a probability of biological success.')
        st.subheader('Hard constraint status');st.warning('HC02 remains PENDING because its threshold is not approved. HC04 remains PENDING because economic comparability is not confirmed. The ranking below is exploratory only.')
        q=r['candidates'].copy();q['Crop']=q.crop_id.map(CROPS)
        st.dataframe(q[['Crop','HC01','HC02','HC03','HC04','feasibility_status','exclusion_reasons']],use_container_width=True,hide_index=True)
with tabs[3]:
    if r is None: st.info('Run the model to calculate scenario-adjusted economics.')
    else:
        q=r['candidates'].copy();q['Crop']=q.crop_id.map(CROPS)
        st.dataframe(q[['Crop','estimated_yield','reference_price','reference_cost','estimated_revenue','estimated_profit','roi_pct','total_cost']],use_container_width=True,hide_index=True)
        fig=px.bar(q,x='Crop',y='estimated_profit',title='Scenario-adjusted estimated profit per hectare');st.plotly_chart(fig,use_container_width=True)
        st.caption('Profit = historical yield baseline × scenario-adjusted reference price − scenario-adjusted reference cost. Total cost is checked against the user budget.')
with tabs[4]:
    st.subheader('Historical price risk');rr=ECON[['crop_id','price_cv']].copy();rr['Crop']=rr.crop_id.map(CROPS)
    st.bar_chart(rr.set_index('Crop')['price_cv'])
    st.caption('Price CV is a descriptive historical variability indicator; it is not a forecast of future price volatility.')
    if r is not None:
        if st.button('Run 7×7 price/cost shock sensitivity'):
            with st.spinner('Evaluating 49 scenarios…'):
                grid=eng.shock_grid(B,ECON,REF,st.session_state.run_inputs['x'],st.session_state.run_inputs['area'],st.session_state.run_inputs['budget'],dict(zip(['w_s','w_p','w_r'],st.session_state.run_inputs['weights'])))
                st.session_state.shock_grid=grid
        if 'shock_grid' in st.session_state:
            g=st.session_state.shock_grid;piv=g.pivot(index='cost_shock_pct',columns='price_shock_pct',values='top_crop');st.dataframe(piv,use_container_width=True)
with tabs[5]:
    st.subheader('Methodology and limitations')
    st.markdown('''**Constraint status:** HC02 is PENDING until the agronomic threshold is approved; the hybrid gate is shown as diagnostic evidence only. HC04 is PENDING until comparability is explicitly confirmed. The app may show an exploratory ranking based on available research references, but no candidate is labelled FEASIBLE while these checks remain unresolved.

1. **ML classifier (T3.3b):** supplied LightGBM 22-class model; sum probabilities for the seven target crops to obtain candidate mass. The supplied hybrid thresholds (class probability ≥ 0.90, candidate mass ≥ 0.90 and compatibility ≥ 0.05) are displayed as exploratory diagnostics; they are not approved HC02 thresholds.
2. **Crop compatibility (T3.3c):** crop-specific StandardScaler + Ledoit-Wolf covariance + Mahalanobis distance; conformity score threshold 0.05. This is separate from class probability.
3. **Economics (T3.4c/T3.4d):** six-year historical yield, reference price and reference cost; scenario shocks are limited to ±30%.
4. **Price risk (T3.5):** historical price coefficient of variation (CV).
5. **Constraints (T3.2):** HC01 target alternative, HC02 hybrid agronomic screening, HC03 budget, HC04 data validity/completeness; remains PENDING while comparability_confirmed=false.
6. **MCDA (T3.6–T3.8/T3.10):** M3 integrated T3.10 fixed bounds (sourced from engine_config.json), three supplied risk profiles, weighted score = suitability contribution + profit contribution − risk penalty.

**Limitations:** no field-level external validation; historical median yield is not a yield prediction; wholesale price and projected cost are proxies; six annual observations only; NPK units and rainfall period are unverified; thresholds and weights are conditional research policies. The supplied configuration marks ranking readiness and field validation as false.''')
    st.subheader('Input features and model ranges')
    st.dataframe(pd.DataFrame([{'Feature':LABELS[f],'Minimum':bounds[f][0],'Maximum':bounds[f][1]} for f in features]),use_container_width=True,hide_index=True)
    st.subheader('Source artifacts');st.write('Model: `models/t3_3/22_classes.joblib` · Compatibility profiles: `models/t3_3c/crop_profiles.joblib` · Economic reference: `data/economic_reference.csv` · Price risk: `data/price_risk_reference.csv`.')
