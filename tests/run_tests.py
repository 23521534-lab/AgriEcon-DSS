"""AgriEcon-DSS test suite.  Run from the repository root:  python tests/run_tests.py

Prints a PASS/FAIL table. Exit code is non-zero if any test fails.
Layers: dataset loading, model loading/inference, economics, ranking, budget filter,
Top-K, CSV export, and Streamlit runtime (headless AppTest).
"""
import io
import sys
import traceback
import warnings
from pathlib import Path

warnings.simplefilter("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

import engine as eng

RESULTS = []


def test(name, expected):
    def deco(fn):
        try:
            actual = fn() or "ok"
            RESULTS.append((name, expected, actual, "PASS"))
        except Exception as ex:  # noqa: BLE001
            RESULTS.append((name, expected, f"{type(ex).__name__}: {ex}", "FAIL"))
            traceback.print_exc()
        return fn
    return deco


bundle = eng.load_bundle(ROOT)
F = bundle["features"]
dataset, econ, risk = eng.load_tables(ROOT)
W = np.array(eng.PROFILES["Balanced"])
prof = {c: g[F].median().to_dict() for c, g in dataset.groupby("_crop_normalized")}


def run(x=None, area=1.0, budget=1e6, w=W, ps=0.0, cs=0.0, inc=False):
    x = x or prof["rice"]
    return eng.score_alternatives(econ, eng.suitability_table(bundle, x), area, budget, w, ps, cs, inc)


@test("Dataset loading", "5 CSVs load; 500x9 Dataset A; no NaN; 5 unique crop_ids; merge keeps 5 rows")
def _():
    assert dataset.shape == (500, 9) and dataset.isna().sum().sum() == 0
    assert len(econ) == 5 and econ.crop_id.is_unique and set(econ.crop_id) == set(eng.CROPS)
    needed = ["crop_id", "risk_score", "cost_comparability", "expected_price_inr_kg", "expected_yield_kg_ha",
              "expected_cost_inr_ha", "expected_profit_inr_ha", "limited_cost", "cost_file_avg_inr_ha"]
    assert not [c for c in needed if c not in econ.columns]
    return f"Dataset A {dataset.shape}; merged economic table {econ.shape}; all required columns present"


@test("Model loading", "RandomForest, 7 features, 5 classes equal to economic crop_ids")
def _():
    m = bundle["model"]
    assert type(m).__name__ == "RandomForestClassifier" and m.n_estimators == 500
    assert list(m.feature_names_in_) == F and len(F) == 7
    assert set(map(str, m.classes_)) == set(econ.crop_id)
    return f"{type(m).__name__}, n_estimators={m.n_estimators}, classes={list(m.classes_)}"


@test("Model inference", "Probabilities in [0,1], sum to 1 for all 500 rows; typical profiles map to own crop")
def _():
    P = bundle["model"].predict_proba(dataset[F])
    assert np.all((P >= 0) & (P <= 1)) and np.allclose(P.sum(1), 1)
    for c, x in prof.items():
        s = eng.suitability_table(bundle, x)
        assert np.isclose(s.suitability.sum(), 1)
        assert s.sort_values("suitability").iloc[-1].crop_id == c, c
    return "500/500 rows valid; 5/5 typical-crop profiles predicted as the matching crop"


@test("Economic calculations", "Engine reproduces baseline file revenue/profit/ROI at 0% shock; shocks behave as specified")
def _():
    t = run().set_index("crop_id")
    b = econ.set_index("crop_id")
    assert np.allclose(t.revenue_ha, b.expected_revenue_inr_ha.loc[t.index])
    assert np.allclose(t.profit_ha, b.expected_profit_inr_ha.loc[t.index])
    assert np.allclose(t.roi_pct, 100 * b.expected_roi.loc[t.index])
    t2 = run(ps=-0.3, cs=0.3, area=2.5).set_index("crop_id")
    r = "rice"
    exp_profit = b.expected_yield_kg_ha[r] * b.expected_price_inr_kg[r] * 0.7 - b.expected_cost_inr_ha[r] * 1.3
    assert np.isclose(t2.profit_ha[r], exp_profit)
    assert np.isclose(t2.total_cost[r], b.expected_cost_inr_ha[r] * 1.3 * 2.5)
    return "rev/profit/ROI match baseline for 5/5 crops; -30% price, +30% cost, 2.5 ha verified by hand formula"


@test("Decision ranking", "Ranks 1..n contiguous, descending score; weights sum 1; formula reproduced; ties deterministic")
def _():
    for prof_name, w in eng.PROFILES.items():
        assert np.isclose(sum(w), 1)
        t = run(w=np.array(w))
        f = t[t.rankable]
        assert list(f["rank"]) == list(range(1, len(f) + 1))
        assert f.decision_score.is_monotonic_decreasing
        ws, wp, wr = w
        assert np.allclose(t.decision_score, ws * t.suitability + wp * t.profit_norm - wr * t.risk_norm)
        assert np.allclose(t.score_0_1, (t.decision_score + wr).clip(0, 1))
        assert t[~t.rankable]["rank"].isna().all()
    assert np.isclose(eng.normalize_weights([40, 40, 20]).sum(), 1)
    assert np.allclose(eng.normalize_weights([0, 0, 0]), eng.PROFILES["Balanced"])
    a = run(w=np.array([1.0, 0, 0]))  # many exact ties -> must be reproducible and ordered by suitability then name
    b = run(w=np.array([1.0, 0, 0]))
    assert list(a.crop_id) == list(b.crop_id)
    tied = a[a.rankable & (a.suitability < 0.01)]
    assert list(tied.crop_id) == sorted(tied.crop_id)
    return "3 risk profiles + zero-weight fallback + all-ties case verified"


@test("Budget filtering", "total_cost<=budget rule incl. exact boundary; tiny budget -> 0 rankable; Banana gated by comparability")
def _():
    t = run(budget=1e6)
    assert not bool(t.loc[t.crop_id == "banana", "rankable"].item())   # default: Banana not rankable (limited comparability)
    rice_cost = float(econ.set_index("crop_id").expected_cost_inr_ha["rice"])
    on = run(budget=rice_cost, area=1.0)  # exactly equal -> allowed
    assert bool(on.set_index("crop_id").budget_ok["rice"])
    off = run(budget=rice_cost - 0.01, area=1.0)
    assert not bool(off.set_index("crop_id").budget_ok["rice"])
    assert run(budget=1000).rankable.sum() == 0
    assert run(budget=0).rankable.sum() == 0
    big = run(budget=1e9, area=1.0, inc=True)
    assert big.rankable.sum() == 5
    assert run(budget=1e9, area=10000.0, inc=False).rankable.sum() == 4   # 4 comparable crops, all <= 5.7e8
    assert run(budget=1e9, area=10000.0, inc=True).rankable.sum() == 4    # Banana 2.96e9 > 1e9 -> still over budget
    return "boundary, tiny/zero/large budgets, Banana override verified"


@test("Top-K output", "Top-K <= requested; fewer available than K handled; empty handled")
def _():
    t = run(budget=45000)          # only chickpea, pigeonpea, maize affordable
    f = t[t.rankable]
    assert 0 < len(f) < 5
    for k in (1, 3, 5):
        assert len(f.head(k)) == min(k, len(f))
    assert run(budget=100).rankable.sum() == 0 and len(run(budget=100)[lambda d: d.rankable]) == 0
    return f"budget 45,000 -> {len(f)} rankable; K=5 returns {len(f.head(5))}; 0-feasible case returns empty frame"


@test("Scenario / weight sensitivity", "Sensitivity frequencies sum to 100%; grid has 49 cells; reproducible")
def _():
    t = run()
    s = eng.weight_sensitivity(t, W)
    assert np.isclose(s.first_place_pct.sum(), 100) and s.equals(eng.weight_sensitivity(t, W))
    g = eng.shock_grid(econ, eng.suitability_table(bundle, prof["rice"]), 1.0, 1e6, W, False)
    assert len(g) == 49 and g.top_crop.notna().all()
    assert eng.weight_sensitivity(run(budget=100), W).empty
    return f"rice profile first-place: {dict(zip(s.crop, s.first_place_pct.round(1)))}"


@test("CSV export", "Export frame has run parameters, Top-K rows, round-trips through CSV")
def _():
    t = run(budget=1e6)
    top = t[t.rankable].head(3)
    runp = dict(area=1.0, budget=1e6, pshock=0.0, cshock=0.0)
    ex = eng.build_export(top, runp, W, False)
    back = pd.read_csv(io.BytesIO(ex.to_csv(index=False).encode("utf-8-sig")), encoding="utf-8-sig")
    assert len(back) == 3 and back["crop"].tolist() == top["crop"].tolist()
    assert "weights=0.40/0.40/0.20" in back.run_parameters[0]
    return f"{back.shape[0]} rows x {back.shape[1]} cols; round-trip OK"


# ------------------------------------------------------- Streamlit runtime
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(ROOT / "app.py")


def fresh():
    return AppTest.from_file(APP, default_timeout=90).run()


def click_run(at):
    [b for b in at.button if "Run AgriEcon" in b.label][0].click().run()
    return at


def slider(at, label):
    return [s for s in at.slider if s.label == label][0]


@test("Streamlit runtime", "No exceptions on load, run, and 18 interaction scenarios; results persist across widget changes")
def _():
    log = []
    at = fresh(); assert not at.exception, at.exception
    assert [t.label for t in at.tabs][:2] == ["Overview", "Recommendations"]
    click_run(at); assert not at.exception, at.exception
    assert any(m.label == "Rankable" for m in at.metric)
    n_metrics = len(at.metric); log.append("default run")

    # persistence: widgets OUTSIDE the form must not wipe results (original app bug)
    slider(at, "Top-K").set_value(2).run(); assert not at.exception and any(m.label == 'Rankable' for m in at.metric)
    log.append("Top-K change keeps results")
    [s for s in at.selectbox if s.label == "Risk profile"][0].set_value("Risk-averse").run()
    assert not at.exception and any(m.label == 'Rankable' for m in at.metric); log.append("risk profile change keeps results")
    [s for s in at.selectbox if s.label == "Alternative A"][0].set_value("rice").run()
    assert not at.exception and any(m.label == 'Rankable' for m in at.metric); log.append("pairwise selector keeps results")
    slider(at, "Top-K").set_value(5).run(); assert not at.exception; log.append("Top-K=5 (<5 rankable)")
    slider(at, "Top-K").set_value(1).run(); assert not at.exception; log.append("Top-K=1")

    [t for t in at.toggle][0].set_value(True).run(); assert not at.exception
    slider(at, "Suitability weight").set_value(0); slider(at, "Profitability weight").set_value(0)
    slider(at, "Price-risk weight").set_value(0); at.run(); assert not at.exception; log.append("all-zero custom weights")
    slider(at, "Price-risk weight").set_value(100).run(); assert not at.exception; log.append("custom weights")
    [t for t in at.toggle][0].set_value(False).run()

    [c for c in at.checkbox if c.label.startswith("Include Banana")][0].set_value(True).run()
    assert not at.exception; log.append("Banana override")

    # presets + extreme inputs through the form
    at = fresh()
    [s for s in at.selectbox if s.label == "Example soil/climate profile"][0].set_value(
        "Typical Banana conditions (Dataset A median)").run(); assert not at.exception
    click_run(at); assert not at.exception; log.append("banana preset")
    for lab, val in [("Total budget (INR)", 0.0), ("Total budget (INR)", 1000.0), ("Total budget (INR)", 1e9)]:
        at = fresh(); [n for n in at.number_input if n.label == lab][0].set_value(val); click_run(at)
        assert not at.exception, (lab, val, at.exception)
    log.append("budget 0 / 1,000 / 1e9")
    at = fresh()
    for f in at.number_input:
        if f.label.startswith(("Nitrogen", "Phosphorus", "Potassium", "Temperature", "Humidity", "Soil pH", "Rainfall")):
            f.set_value(f.min)
    click_run(at); assert not at.exception; log.append("all inputs at minimum")
    at = fresh()
    for f in at.number_input:
        if f.label.startswith(("Nitrogen", "Phosphorus", "Potassium", "Temperature", "Humidity", "Soil pH", "Rainfall")):
            f.set_value(f.max)
    [n for n in at.number_input if n.label.startswith("Cultivation")][0].set_value(10000.0)
    click_run(at); assert not at.exception; log.append("all inputs at maximum, 10,000 ha")
    at = fresh(); slider(at, "Price change (%)").set_value(-30); slider(at, "Cost change (%)").set_value(30)
    click_run(at); assert not at.exception; log.append("price -30% / cost +30%")
    at = fresh(); slider(at, "Price change (%)").set_value(30); slider(at, "Cost change (%)").set_value(-30)
    click_run(at); assert not at.exception; log.append("price +30% / cost -30%")
    at = fresh(); click_run(at)
    [n for n in at.number_input if n.label == "Total budget (INR)"][0].set_value(1000.0); click_run(at)
    assert not at.exception and any("No alternative passes" in e.value for e in at.error); log.append("empty-result message shown")
    assert at.get("download_button") is not None
    return "; ".join(log)


if __name__ == "__main__":
    w = max(len(r[0]) for r in RESULTS)
    print(f"\n{'Test'.ljust(w)} | Status | Actual result")
    for name, exp, act, st in RESULTS:
        print(f"{name.ljust(w)} | {st:6} | {act}")
    failed = [r for r in RESULTS if r[3] != "PASS"]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} passed")
    sys.exit(1 if failed else 0)
