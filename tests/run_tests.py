from pathlib import Path
import sys, json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import engine
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
B=engine.load_bundle(ROOT); ECON,REF,RISK=engine.load_tables(ROOT)
cfg=json.loads((ROOT/'config/suitability_config.json').read_text())
x={'N':40.722,'P':67.167,'K':79.444,'temperature':18.916,'humidity':16.794,'ph':7.399,'rainfall':78.500}
s,info=engine.suitability_table(B,x,cfg)
assert len(s)==7 and set(s.crop_id)==set(engine.CROPS)
assert 0<=info['candidate_mass']<=1
assert B['classifier']['model'].predict_proba
res=engine.score_alternatives(B,ECON,REF,x,1,40000,engine.PROFILES['Balanced'],k=3)
assert len(res['candidates'])==7
assert set(res['candidates'].feasibility_status)<= {'FEASIBLE','INFEASIBLE','PENDING'}
assert res['candidates']['HC02'].eq('PENDING').all(), 'HC02 must remain pending until threshold approval'
assert res['candidates']['HC04'].eq('PENDING').all(), 'HC04 must remain pending until comparability confirmation'
assert res['candidates']['fixture_only'].all(), 'Fixture provenance must be retained'
assert res['metadata']['ranking_ready'] is False
assert res['metadata']['decision_engine_ready'] is False
assert res['metadata']['field_validated'] is False
assert res['metadata']['fixture_only'] is True
assert res['metadata']['ranking_scope']=='EXPLORATORY_CONDITIONAL_ONLY'
assert len(res['top_k']) > 0, 'Exploratory ranking should remain available for demo'
print('PASS: model load, 7-crop mapping, compatibility, economics, pending HC02/HC04, fixture provenance, T3.10 M3, exploratory ranking pipeline.')
sens=engine.weight_sensitivity(res,engine.PROFILES['Balanced'],n_sim=30)
assert len(sens)>0
grid=engine.shock_grid(B,ECON,REF,x,1,40000,engine.PROFILES['Balanced'],k=1)
assert len(grid)==49
print('Candidate mass:',info.get('candidate_mass'),'Exploratory Top-K rows:',len(res['top_k']))
print('Sensitivity rows:',len(sens),'Scenario grid rows:',len(grid))
print('Feasibility statuses:',res['candidates'].feasibility_status.value_counts().to_dict())


# Regression checks: bundled fixture CSVs must not contradict current HC policy.
fixture_candidates=pd.read_csv(ROOT/'data/research_fixture_user_candidates.csv')
fixture_ranked=pd.read_csv(ROOT/'data/research_fixture_user_ranked.csv')
rules=pd.read_csv(ROOT/'data/hard_constraint_rules.csv')
assert fixture_candidates['HC02'].eq('PENDING').all()
assert fixture_candidates['HC04'].eq('PENDING').all()
assert fixture_candidates['feasibility_status'].eq('PENDING').all()
assert not fixture_candidates['feasible'].astype(bool).any()
assert fixture_candidates['fixture_only'].astype(bool).all()
assert fixture_ranked.empty, 'No stale precomputed FEASIBLE ranking rows may remain'
assert rules.loc[rules.constraint_id.eq('HC02'),'status'].iloc[0]=='THRESHOLD_PENDING'
assert rules.loc[rules.constraint_id.eq('HC04'),'status'].iloc[0]=='PENDING_COMPARABILITY_CONFIRMATION'
assert 'No exploratory candidate' in open(ROOT/'engine.py',encoding='utf-8').read()
print('PASS: fixture consistency, no stale ranked fixture, HC rule-register alignment, scenario fallback wording.')
