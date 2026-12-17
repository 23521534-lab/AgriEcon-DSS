import math
import pandas as pd

def number(x):
    try:
        if isinstance(x, bool): return None
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None

def validate_inputs(budget, area, suitability_min=None):
    b, a = number(budget), number(area)
    if b is None or b < 0 or a is None or a <= 0:
        raise ValueError('Budget must be nonnegative; area must be positive; both finite.')
    t = number(suitability_min)
    if suitability_min is not None and (t is None or not 0 <= t <= 1):
        raise ValueError('Suitability threshold must be in [0,1].')
    return b, a, t

def filter_candidates(candidates, alternatives, budget, area, suitability_min=None, comparable=False):
    b,a,t = validate_inputs(budget,area,suitability_min)
    if not candidates.crop_id.is_unique or candidates.crop_id.isna().any():
        raise ValueError('Invalid crop keys')
    rows=[]
    for row in candidates.to_dict('records'):
        s,p,r,c = [number(row.get(k)) for k in ['suitability_score','estimated_profit','price_cv','reference_cost']]
        hc1 = 'PASS' if row['crop_id'] in alternatives else 'FAIL'
        hc2 = 'FAIL' if s is not None and not 0 <= s <= 1 else ('PENDING' if s is None or t is None else ('PASS' if s >= t else 'FAIL'))
        total = c*a if c is not None else None
        hc3 = 'PENDING' if c is None else ('PASS' if c > 0 and math.isfinite(total) and total <= b else 'FAIL')
        invalid = (s is not None and not 0 <= s <= 1) or (r is not None and r < 0)
        hc4 = 'FAIL' if invalid else ('PASS' if comparable is True and all(v is not None for v in [s,p,r]) else 'PENDING')
        checks = dict(HC01=hc1, HC02=hc2, HC03=hc3, HC04=hc4)
        status = 'INFEASIBLE' if 'FAIL' in checks.values() else ('PENDING' if 'PENDING' in checks.values() else 'FEASIBLE')
        rows.append(dict(**row, **checks, total_cost=total, feasibility_status=status, feasible=status=='FEASIBLE', exclusion_reasons='; '.join(k+':'+v for k,v in checks.items() if v!='PASS')))
    return pd.DataFrame(rows)
