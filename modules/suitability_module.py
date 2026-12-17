import numpy as np
import pandas as pd

def suitability_scores(inputs, bundle, config):
    features=config['features']; crops=config['alternatives']
    if set(inputs)!=set(features) or any(isinstance(v,(bool,np.bool_)) for v in inputs.values()):
        raise ValueError('Invalid input fields or types')
    x=pd.DataFrame([inputs])[features].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(x.to_numpy()).all(): raise ValueError('Nonfinite input')
    if (x[['N','P','K','rainfall']]<0).any().any() or not x.humidity.between(0,100).all() or not x.ph.between(0,14).all(): raise ValueError('Invalid physical input')
    outside=[f for f in features if not bundle['training_bounds'][f][0]<=x[f].iloc[0]<=bundle['training_bounds'][f][1]]
    if outside:
        return pd.DataFrame({'crop_id':crops,'suitability_score':np.nan,'HC02':'PENDING'}), {'status':'OUTSIDE_TRAINING_RANGE','outside_features':outside,'allow_ranking':False}
    p=bundle['model'].predict_proba(x)[0]; labels=list(bundle['encoder'].classes_)
    if not np.isfinite(p).all() or (p<0).any() or not np.isclose(p.sum(),1): raise ValueError('Invalid probabilities')
    scores=np.array([p[labels.index(c)] for c in crops]); mass=float(scores.sum()); t=config['suitability_min']; m=config['candidate_mass_min']
    passed=(scores>=t)&(mass>=m)
    status='CANDIDATES_AVAILABLE' if passed.any() else 'INSUFFICIENT_AGRONOMIC_EVIDENCE'
    return pd.DataFrame({'crop_id':crops,'suitability_score':scores,'HC02':np.where(passed,'PASS','FAIL')}), {'status':status,'candidate_mass':mass,'outside_candidate_probability':1-mass,'allow_ranking':bool(passed.any())}
