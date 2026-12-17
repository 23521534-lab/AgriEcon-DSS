"""AgriEcon-DSS engine: conditional research integration (IS254).
Uses the supplied 22-class LightGBM artifact, T3.3b candidate-mass screening,
T3.3c Ledoit-Wolf/Mahalanobis crop profiles, and T3.4c-3.10 economic decision modules.
This is NOT field validated; all recommendations are conditional research outputs.
"""
from pathlib import Path
import json, warnings
import joblib
import numpy as np
import pandas as pd
from modules import suitability_module as agr
from modules import compatibility_module as compat
from modules import constraint_filtering as constraints
from modules import profitability_module as profit
from modules import normalization_module as norm
from modules import weighted_scoring_module as scoring
from modules import ranking_module as ranking
from modules import risk_preference_module as preferences
from modules import explanation_module as explanation

CROPS=['blackgram','chickpea','lentil','maize','mungbean','pigeonpea','rice']
CROP_LABELS={'blackgram':'Blackgram','chickpea':'Chickpea','lentil':'Lentil','maize':'Maize','mungbean':'Mungbean','pigeonpea':'Pigeonpea','rice':'Rice'}
PROFILES={'Risk-averse':(.40,.20,.40),'Balanced':(.40,.40,.20),'Risk-seeking':(.40,.50,.10)}

def load_bundle(root):
    root=Path(root)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        classifier=joblib.load(root/'models/t3_3/22_classes.joblib')
        profiles=joblib.load(root/'models/t3_3c/crop_profiles.joblib')
    if classifier.get('features') != profiles.get('features') or profiles.get('crops') != CROPS:
        raise ValueError('Model/profile feature or crop schema mismatch')
    return {'classifier':classifier,'profiles':profiles}

def load_tables(root):
    root=Path(root)
    economic=pd.read_csv(root/'data/economic_reference.csv')
    risk=pd.read_csv(root/'data/price_risk_reference.csv')
    reference=pd.read_csv(root/'data/profitability_reference.csv')
    # Check that the yield/price/cost baseline is the same across source tables.
    chk=economic.merge(reference,on='crop_id',suffixes=('_econ','_profit'),validate='one_to_one')
    for a,b in [('historical_yield','estimated_yield'),('reference_price_econ','reference_price_profit'),('reference_cost_econ','reference_cost_profit')]:
        if not np.allclose(chk[a],chk[b],rtol=1e-10,atol=1e-8): raise ValueError(f'Economic reference mismatch: {a}')
    economic=economic.drop(columns=['price_cv']).merge(risk,on='crop_id',validate='one_to_one')
    if set(economic.crop_id)!=set(CROPS) or len(economic)!=7: raise ValueError('Economic table must contain exactly seven target crops')
    return economic,reference,risk

def normalize_weights(w):
    if isinstance(w,dict): return {k:float(v) for k,v in w.items()}
    a=np.asarray(w,dtype=float)
    if a.shape!=(3,) or not np.isfinite(a).all() or (a<0).any() or a.sum()<=0: a=np.array(PROFILES['Balanced'])
    a=a/a.sum()
    return dict(zip(['w_s','w_p','w_r'],a.tolist()))

def suitability_table(bundle, inputs, suitability_config):
    scores,info=agr.suitability_scores(inputs,bundle['classifier'],suitability_config)
    # Crop-profile compatibility is a separate criterion, not class probability.
    comp=compat.assess(inputs,bundle['profiles'],0.05)
    out=comp.merge(scores[['crop_id','suitability_score','HC02']].rename(columns={'suitability_score':'class_probability','HC02':'class_gate'}),on='crop_id',validate='one_to_one')
    out=out.rename(columns={'suitability_score':'compatibility_score','HC02':'compatibility_gate'})
    out['candidate_mass']=info.get('candidate_mass',np.nan)
    out['agronomic_status']=info['status']
    if info['status']=='OUTSIDE_TRAINING_RANGE' or out.compatibility_gate.eq('PENDING').any():
        out['hybrid_gate']='PENDING'
        out['suitability_score']=np.nan
    else:
        passed=(out.compatibility_gate.eq('PASS') & out.class_gate.eq('PASS') & (float(info.get('candidate_mass',0))>=float(suitability_config['candidate_mass_min'])))
        out['hybrid_gate']=np.where(passed,'PASS','FAIL')
        out['suitability_score']=out.compatibility_score
    return out,info

def score_alternatives(bundle,economic,reference,inputs,area,budget,weights,price_change=0,cost_change=0,k=3):
    area=profit.numeric(area); budget=profit.numeric(budget)
    pc=profit.numeric(price_change); cc=profit.numeric(cost_change)
    if area<=0 or budget<0 or not(-.30<=pc<=.30 and -.30<=cc<=.30): raise ValueError('Area/budget invalid or scenario shock outside ±30%')
    cfg=json.loads((Path(__file__).parent/'config/suitability_config.json').read_text())
    s,info=suitability_table(bundle,inputs,cfg)
    ref=reference.copy(); ref['reference_price']*=1+pc; ref['reference_cost']*=1+cc
    e=profit.estimate_profitability(ref,area,budget).drop(columns=['HC03','total_cost'])
    t=e.merge(economic[['crop_id','price_cv','n_years','selection_status']],on='crop_id',validate='one_to_one').merge(s,on='crop_id',validate='one_to_one')
    t['total_cost']=t.reference_cost*area
    # HC01: target crop; HC02: hybrid gate; HC03: budget; HC04: data integrity/comparability.
    t['HC01']=np.where(t.crop_id.isin(CROPS),'PASS','FAIL')
    # HC02 remains PENDING: the source rule register marks its threshold as THRESHOLD_PENDING.
    # The hybrid gate is retained as diagnostic evidence only, not an approved hard constraint.
    t['HC02']='PENDING'
    t['HC03']=np.where(t.total_cost<=budget,'PASS','FAIL')
    valid=(np.isfinite(t[['estimated_yield','reference_price','reference_cost','price_cv','suitability_score']]).all(axis=1)
           & t.reference_cost.gt(0) & t.price_cv.ge(0) & t.selection_status.eq('INCLUDE_CONDITIONAL'))
    # HC04 cannot PASS until economic comparability is explicitly confirmed in config.
    comparability_confirmed=bool(json.loads((Path(__file__).parent/'config/constraint_config.json').read_text()).get('comparability_confirmed',False))
    t['HC04']=np.where(valid & comparability_confirmed,'PASS','PENDING')
    checks=t[['HC01','HC02','HC03','HC04']]
    t['feasibility_status']=np.select([checks.eq('FAIL').any(axis=1),checks.eq('PENDING').any(axis=1)],['INFEASIBLE','PENDING'],default='FEASIBLE')
    t['feasible']=t.feasibility_status.eq('FEASIBLE')
    t['exclusion_reasons']=checks.apply(lambda r:'; '.join(f'{h}:{v}' for h,v in r.items() if v!='PASS'),axis=1)
    engine_cfg=json.loads((Path(__file__).parent/'config/engine_config.json').read_text())
    t['fixture_only']=bool(engine_cfg['normalization'].get('fixture_only',True)); t['profile']='custom'; t['price_change']=pc; t['cost_change']=cc
    t['ranking_scope']='EXPLORATORY_CONDITIONAL_ONLY'
    bounds=engine_cfg['normalization']['bounds']
    # Exploratory ranking pool: only HC01 and HC03 must PASS; unresolved HC02/HC04 remain PENDING.
    # These rows are never relabelled FEASIBLE and must not be presented as validated recommendations.
    ranking_pool=(t.HC01.eq('PASS') & t.HC03.eq('PASS') & t[['estimated_yield','reference_price','reference_cost','price_cv','suitability_score']].apply(lambda c: np.isfinite(pd.to_numeric(c,errors='coerce'))).all(axis=1))
    f=t.loc[ranking_pool].copy()
    if not f.empty:
        f=norm.normalize_criteria(f,bounds)
        w=normalize_weights(weights)
        f=scoring.weighted_score(f,w,include_pending=True)
        ranked=ranking.rank_candidates(f,include_pending=True)
    else: ranked=pd.DataFrame(columns=['crop_id','rank','decision_score','suitability_contribution','profit_contribution','risk_penalty'])
    explained=explanation.explain(t,ranked,k)
    explained['agronomic_note']='Exploratory compatibility score; not biological feasibility.'
    if len(ranked):
        top=ranked.head(int(k)).copy()
        pairs=pd.DataFrame([explanation.compare(ranked.iloc[0],r,allow_pending=True) for _,r in ranked.iloc[1:].iterrows()])
    else:
        top=ranked.copy(); pairs=pd.DataFrame()
    meta={'scope':'CONDITIONAL_RESEARCH_ONLY','agronomic_status':info['status'],'candidate_mass':info.get('candidate_mass'),
          'requested_k':int(k),'actual_k':len(top),'weights':normalize_weights(weights),'status':'EXPLORATORY_RANKING_AVAILABLE' if len(top) else 'NO_EXPLORATORY_CANDIDATE',
          'ranking_ready':False,'decision_engine_ready':False,'field_validated':False,
          'fixture_only':bool(engine_cfg['normalization'].get('fixture_only',True)),
          'ranking_scope':'EXPLORATORY_CONDITIONAL_ONLY','HC02_policy_status':'THRESHOLD_PENDING',
          'HC04_comparability_confirmed':comparability_confirmed,
          'limitations':['Historical median yield, not a yield prediction','Wholesale price and projected economic cost proxies','Six annual observations; price CV is descriptive','Exploratory hybrid gate; no field validation','NPK units and rainfall period unverified','HC02 threshold is pending; hybrid gate is diagnostic only','HC04 comparability is not confirmed','Exploratory ranking is not a feasibility approval','Ranking policy remains conditional research; not field validated']}
    return {'candidates':explained,'ranked':ranked,'top_k':top,'pairwise':pairs,'suitability':s,'metadata':meta}

def weight_sensitivity(result,weights,n_sim=300,seed=42):
    f=result['ranked']
    if f.empty:return pd.DataFrame(columns=['crop_id','first_place_pct'])
    rng=np.random.default_rng(seed); base=np.array(list(normalize_weights(weights).values())); counts=np.zeros(len(f))
    for _ in range(n_sim):
        w=np.maximum(.001,base*rng.uniform(.8,1.2,3));w=w/w.sum()
        scores=w[0]*f.suitability_normalized.to_numpy()+w[1]*f.profit_normalized.to_numpy()-w[2]*f.risk_normalized.to_numpy()
        counts[int(np.argmax(scores))]+=1
    return pd.DataFrame({'crop_id':f.crop_id,'first_place_pct':100*counts/n_sim}).sort_values('first_place_pct',ascending=False)

def shock_grid(bundle,economic,reference,inputs,area,budget,weights,k=1):
    rows=[]
    for ps in [-30,-20,-10,0,10,20,30]:
        for cs in [-30,-20,-10,0,10,20,30]:
            r=score_alternatives(bundle,economic,reference,inputs,area,budget,weights,ps/100,cs/100,k)
            rows.append({'price_shock_pct':ps,'cost_shock_pct':cs,'top_crop':r['top_k'].iloc[0].crop_id if len(r['top_k']) else 'No exploratory candidate'})
    return pd.DataFrame(rows)
