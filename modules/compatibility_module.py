import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import StratifiedKFold

def fit_profiles(data, features, crops):
    profiles=[]
    for ref,cal in StratifiedKFold(3,shuffle=True,random_state=42).split(data,data.crop_id):
        a,b=data.iloc[ref],data.iloc[cal]
        scaler=StandardScaler().fit(a[features]); models={}
        for crop in crops:
            x=scaler.transform(a.loc[a.crop_id==crop,features]); z=scaler.transform(b.loc[b.crop_id==crop,features])
            model=LedoitWolf().fit(x)
            models[crop]=(model,model.mahalanobis(z))
        profiles.append((scaler,models))
    return {'features':features,'crops':crops,'profiles':profiles,'bounds':{f:[float(data[f].min()),float(data[f].max())] for f in features}}

def score_profiles(x,bundle):
    f=bundle['features']; x=x[f]; out=[]
    for scaler,models in bundle['profiles']:
        z=scaler.transform(x); scores={}
        for crop,(model,dist) in models.items():
            d=model.mahalanobis(z)
            scores[crop]=(1+(dist[None,:]>=d[:,None]).sum(axis=1))/(len(dist)+1)
        out.append(pd.DataFrame(scores,index=x.index))
    return sum(out)/len(out)

def assess(inputs,bundle,threshold=0.05):
    f=bundle['features']; crops=bundle['crops']
    if set(inputs)!=set(f) or any(isinstance(v,(bool,np.bool_)) for v in inputs.values()): raise ValueError('Invalid fields')
    x=pd.DataFrame([inputs])[f].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(x).all().all() or (x[['N','P','K','rainfall']]<0).any().any() or not x.humidity.between(0,100).all() or not x.ph.between(0,14).all(): raise ValueError('Invalid physical inputs')
    if any(not lo<=x[f].iloc[0]<=hi for f,(lo,hi) in bundle['bounds'].items()):
        return pd.DataFrame({'crop_id':crops,'suitability_score':np.nan,'HC02':'PENDING'})
    s=score_profiles(x,bundle).iloc[0]
    return pd.DataFrame({'crop_id':crops,'suitability_score':s.values,'HC02':np.where(s.values>=threshold,'PASS','FAIL')})
