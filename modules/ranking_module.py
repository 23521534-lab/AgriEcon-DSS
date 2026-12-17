import pandas as pd
import numpy as np
from numbers import Integral
CROPS={'blackgram','chickpea','lentil','maize','mungbean','pigeonpea','rice'}
ORDER=['decision_score','suitability_score','estimated_profit','price_cv','crop_id']
def rank_candidates(candidates,include_pending=False):
    required=set(ORDER+['feasibility_status'])
    if not required<=set(candidates.columns): raise ValueError('Missing ranking columns')
    if candidates.crop_id.isna().any() or not candidates.crop_id.is_unique or not set(candidates.crop_id)<=CROPS: raise ValueError('Invalid crop keys')
    if not candidates.feasibility_status.isin(['FEASIBLE','INFEASIBLE','PENDING']).all(): raise ValueError('Invalid status')
    for key in ['profile','scenario']:
        if key in candidates and candidates[key].nunique(dropna=False)>1: raise ValueError('Rank one scenario/profile at a time')
    allowed=['FEASIBLE','PENDING'] if include_pending else ['FEASIBLE']
    t=candidates.loc[candidates.feasibility_status.isin(allowed)].copy()
    for c in ORDER[:-1]:
        if t[c].map(lambda x:isinstance(x,(bool,np.bool_))).any(): raise ValueError('Boolean criterion')
        t[c]=pd.to_numeric(t[c],errors='raise')
        if not np.isfinite(t[c]).all(): raise ValueError('Nonfinite criterion')
    if not t.suitability_score.between(0,1).all() or not t.decision_score.between(-1,1).all() or (t.price_cv<0).any(): raise ValueError('Invalid criterion range')
    t=t.sort_values(ORDER,ascending=[False,False,False,True,True]).reset_index(drop=True)
    t['rank']=np.arange(1,len(t)+1,dtype=int)
    return t

def select_top_k(candidates,k=3):
    if isinstance(k,(bool,np.bool_)) or not isinstance(k,Integral) or k<1: raise ValueError('K must be a positive integer')
    t=rank_candidates(candidates).head(k).copy()
    return t
