import pandas as pd
import numpy as np

def explain(candidates, ranked, k=3):
    if not candidates.crop_id.is_unique or not ranked.crop_id.is_unique: raise ValueError('Duplicate crop')
    if not candidates.feasibility_status.isin(['FEASIBLE','INFEASIBLE','PENDING']).all(): raise ValueError('Invalid status')
    expected=candidates.loc[candidates.feasibility_status.isin(['FEASIBLE','PENDING']),'crop_id'] if 'rank' in ranked else candidates.loc[candidates.feasibility_status.eq('FEASIBLE'),'crop_id']
    if set(ranked.crop_id)!=set(expected): raise ValueError('Ranking coverage mismatch')
    cols=['crop_id','rank','decision_score','suitability_contribution','profit_contribution','risk_penalty']
    t=candidates.drop(columns=cols[1:],errors='ignore').merge(ranked[cols],on='crop_id',how='left',validate='one_to_one')
    t['top_k']=t['rank'].le(k)
    def reason(r):
        if r.feasibility_status=='PENDING' and pd.notna(r.get('rank')):
            return f"Exploratory rank {int(r['rank'])}; HC02/HC04 remain PENDING; not a feasibility approval."
        if r.feasibility_status!='FEASIBLE':
            reasons=[f'{h}: {r[h]}' for h in ['HC01','HC02','HC03','HC04'] if h in r and r[h] in ['FAIL','PENDING']]
            return ('Excluded' if r.feasibility_status=='INFEASIBLE' else 'Pending')+': '+('; '.join(reasons) or 'Constraint details unavailable')
        return f"Rank {int(r['rank'])}; {'within Top-K' if r.top_k else 'outside Top-K'}; suitability +{r.suitability_contribution:.6f}, profit +{r.profit_contribution:.6f}, risk penalty -{r.risk_penalty:.6f}; score {r.decision_score:.6f}."
    t['explanation']=t.apply(reason,axis=1)
    t['evidence_note']=np.where(t.get('fixture_only',False),'Controlled fixture; suitability assumed; economic proxies, not field advice.','Conditional research; economic proxies, not field advice.')
    return t

def compare(a,b,allow_pending=False):
    allowed=['FEASIBLE','PENDING'] if allow_pending else ['FEASIBLE']
    if a.feasibility_status not in allowed or b.feasibility_status not in allowed: raise ValueError('Compare feasible alternatives only')
    ds=a.suitability_contribution-b.suitability_contribution
    dp=a.profit_contribution-b.profit_contribution
    dr=b.risk_penalty-a.risk_penalty
    return dict(crop_a=a.crop_id,crop_b=b.crop_id,delta_suitability=ds,delta_profit=dp,delta_risk_effect=dr,score_gap=a.decision_score-b.decision_score,raw_profit_gap=a.estimated_profit-b.estimated_profit,price_cv_gap=a.price_cv-b.price_cv)
