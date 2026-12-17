import math
import pandas as pd
import numpy as np
CROPS=('blackgram','chickpea','lentil','maize','mungbean','pigeonpea','rice')

def numeric(value):
    if isinstance(value,(bool,np.bool_)): raise ValueError('Boolean is not numeric input')
    try: value=float(value)
    except (TypeError,ValueError,OverflowError) as e: raise ValueError('Invalid number') from e
    if not math.isfinite(value): raise ValueError('Non-finite number')
    return value

def estimate_profitability(reference, area, budget):
    area,budget=numeric(area),numeric(budget)
    if area<=0 or budget<0: raise ValueError('Invalid area or budget')
    cols=['crop_id','estimated_yield','reference_price','reference_cost']
    if not set(cols).issubset(reference.columns): raise ValueError('Missing reference columns')
    t=reference[cols].copy()
    if t.crop_id.isna().any() or not t.crop_id.is_unique or set(t.crop_id)!=set(CROPS): raise ValueError('Invalid crop keys')
    for c in cols[1:]: t[c]=t[c].map(numeric)
    if not t[cols[1:]].gt(0).all().all(): raise ValueError('Nonpositive reference')
    t['estimated_revenue']=t.estimated_yield*t.reference_price
    t['estimated_profit']=t.estimated_revenue-t.reference_cost
    t['roi_pct']=100*t.estimated_profit/t.reference_cost
    t['profit_margin_pct']=100*t.estimated_profit/t.estimated_revenue
    t['break_even_price']=t.reference_cost/t.estimated_yield
    t['break_even_yield']=t.reference_cost/t.reference_price
    t['area_ha']=area; t['budget_inr']=budget
    t['total_cost']=t.reference_cost*area
    t['total_revenue']=t.estimated_revenue*area
    t['total_profit']=t.estimated_profit*area
    if not np.isfinite(t.select_dtypes('number')).all().all(): raise ValueError('Numeric overflow')
    t['HC03']=np.where(t.total_cost<=budget,'PASS','FAIL')
    return t
