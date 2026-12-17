import numpy as np
import pandas as pd
CROPS={'blackgram','chickpea','lentil','maize','mungbean','pigeonpea','rice'}
def validate_weights(weights):
    keys=['w_s','w_p','w_r']
    if set(weights)!=set(keys): raise ValueError('Invalid weight keys')
    if any(isinstance(weights[k],(bool,np.bool_)) for k in keys): raise ValueError('Boolean weight')
    w=np.array([float(weights[k]) for k in keys])
    if not np.isfinite(w).all() or (w<0).any() or not np.isclose(w.sum(),1,rtol=0,atol=1e-10): raise ValueError('Invalid weights')
    return w

def weighted_score(candidates,weights,include_pending=False):
    ws,wp,wr=validate_weights(weights)
    cols=['suitability_normalized','profit_normalized','risk_normalized']
    if not set(['crop_id','feasibility_status']+cols)<=set(candidates.columns): raise ValueError('Missing columns')
    if candidates.crop_id.isna().any() or not candidates.crop_id.is_unique or not set(candidates.crop_id)<=CROPS: raise ValueError('Invalid crop keys')
    if not candidates.feasibility_status.isin(['FEASIBLE','INFEASIBLE','PENDING']).all(): raise ValueError('Invalid feasibility status')
    allowed=['FEASIBLE','PENDING'] if include_pending else ['FEASIBLE']
    t=candidates.loc[candidates.feasibility_status.isin(allowed)].copy()
    for c in cols:
        if t[c].map(lambda x:isinstance(x,(bool,np.bool_))).any(): raise ValueError('Boolean criterion')
        t[c]=pd.to_numeric(t[c],errors='raise')
        if not np.isfinite(t[c]).all() or not t[c].between(0,1).all(): raise ValueError('Invalid criterion')
    t['suitability_contribution']=ws*t[cols[0]]
    t['profit_contribution']=wp*t[cols[1]]
    t['risk_penalty']=wr*t[cols[2]]
    t['decision_score']=t.suitability_contribution+t.profit_contribution-t.risk_penalty
    t['display_score_01']=t.decision_score+wr
    return t
