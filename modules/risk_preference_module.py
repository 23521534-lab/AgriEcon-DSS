from math import isfinite
PROFILES={'risk_averse':{'w_s':.4,'w_p':.2,'w_r':.4},'balanced':{'w_s':.4,'w_p':.4,'w_r':.2},'risk_seeking':{'w_s':.4,'w_p':.5,'w_r':.1}}
def get_weights(profile='balanced'):
    if profile not in PROFILES: raise ValueError('Unknown profile')
    return PROFILES[profile].copy()
def risk_weights(r):
    if isinstance(r,bool): raise ValueError('Invalid risk weight')
    r=float(r)
    if not isfinite(r) or not 0<=r<=.6: raise ValueError('Invalid risk weight')
    return {'w_s':.4,'w_p':.6-r,'w_r':r}
