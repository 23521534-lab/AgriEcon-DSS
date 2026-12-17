import pandas as pd
import numpy as np
CROPS={'blackgram','chickpea','lentil','maize','mungbean','pigeonpea','rice'}
def get_price_risk(reference):
    t=reference[['crop_id','price_cv']].copy()
    if not t.crop_id.is_unique or set(t.crop_id)!=CROPS: raise ValueError('Invalid crop keys')
    t['price_cv']=pd.to_numeric(t.price_cv,errors='raise')
    if not np.isfinite(t.price_cv).all() or (t.price_cv<0).any(): raise ValueError('Invalid CV')
    return t.sort_values('crop_id').reset_index(drop=True)
