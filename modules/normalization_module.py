import pandas as pd
import numpy as np
CROPS={'blackgram','chickpea','lentil','maize','mungbean','pigeonpea','rice'}
def normalize_criteria(candidates,bounds):
    cols=['crop_id','suitability_score','estimated_profit','price_cv']
    if not set(cols).issubset(candidates.columns): raise ValueError('Missing columns')
    t=candidates.copy()
    if t.crop_id.isna().any() or not t.crop_id.is_unique or not set(t.crop_id)<=CROPS: raise ValueError('Invalid crop keys')
    for c in cols[1:]:
        if t[c].map(lambda x:isinstance(x,(bool,np.bool_))).any(): raise ValueError('Boolean input')
        t[c]=pd.to_numeric(t[c],errors='raise')
        if not np.isfinite(t[c]).all(): raise ValueError('Nonfinite input')
    if not t.suitability_score.between(0,1).all() or not t.price_cv.ge(0).all(): raise ValueError('Invalid range')
    t['suitability_normalized']=t.suitability_score
    for c,out in [('estimated_profit','profit_normalized'),('price_cv','risk_normalized')]:
        lo,hi=float(bounds[c]['min']),float(bounds[c]['max'])
        if not np.isfinite([lo,hi,hi-lo]).all() or hi<lo or (c=='price_cv' and lo<0): raise ValueError('Invalid bounds')
        t[out+'_out_of_range']=(t[c]<lo)|(t[c]>hi)
        t[out]=0.5 if hi==lo else (t[c].clip(lo,hi)-lo)/(hi-lo)
    return t
