"""AgriEcon-DSS decision engine (pure functions, no Streamlit dependency).

Methodology is unchanged from the original package:

    Decision score = w_s * Suitability + w_p * NormalizedProfit - w_r * PriceRisk

Suitability  : Random Forest predict_proba for the crop class.
Profit       : (historical yield x scenario price) - scenario cost, per hectare,
               min-max normalised over the *comparable* reference group.
Price risk   : pre-computed FAOSTAT producer-price-index proxy (0 = lowest, 1 = highest
               among the 5 target crops); used as-is.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

CROPS = {"banana": "Banana", "chickpea": "Chickpea", "maize": "Maize",
         "pigeonpea": "Pigeonpea", "rice": "Rice"}

# (suitability, profitability, price-risk) -- each sums to 1.0
PROFILES = {
    "Risk-averse": (0.40, 0.20, 0.40),
    "Balanced": (0.40, 0.40, 0.20),
    "Risk-seeking": (0.40, 0.50, 0.10),
}

LIMITED_TOKENS = {"LIMITED", "PARTIAL", "LIMITED_COMPARABILITY"}


# ----------------------------------------------------------------- loading
def load_bundle(root: Path):
    path = Path(root) / "models" / "suitability_random_forest_5crops.joblib"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(path)


def load_tables(root: Path):
    """Return (dataset_a, merged economic table, price-risk table)."""
    data = Path(root) / "data"
    d = pd.read_csv(data / "dataset_a_5crops.csv")
    e = pd.read_csv(data / "economic_baseline_5crops.csv")
    r = pd.read_csv(data / "price_risk_5crops.csv")
    q = pd.read_csv(data / "economic_quality_5crops.csv")
    c = pd.read_csv(data / "cost_comparability_5crops.csv")
    for x in (e, r, q, c):
        x["crop_id"] = x["crop_id"].astype(str).str.lower()

    # Columns that exist in several files get explicit, source-tagged names so that
    # no merge silently overwrites or drops a column used later.
    c = c.rename(columns={"cost_comparability": "cost_comparability_file",
                          "avg_cost_inr_ha": "cost_file_avg_inr_ha"})
    q = q.rename(columns={"avg_cost_inr_ha": "quality_file_avg_cost_inr_ha",
                          "avg_profit_inr_ha": "quality_file_avg_profit_inr_ha"})
    e = (e.merge(r[["crop_id", "risk_measure", "risk_period", "risk_interpretation"]],
                 on="crop_id", validate="one_to_one")
          .merge(q[["crop_id", "economic_quality_flag", "economic_quality_note",
                    "quality_file_avg_cost_inr_ha", "quality_file_avg_profit_inr_ha"]],
                 on="crop_id", validate="one_to_one")
          .merge(c[["crop_id", "cost_definition", "cost_geography", "comparability_note",
                    "cost_comparability_file", "cost_file_avg_inr_ha"]],
                 on="crop_id", validate="one_to_one"))
    e["crop"] = e.crop_id.map(CROPS)
    # A crop is "limited" if ANY of the three project files flags it.
    flags = pd.DataFrame({
        "a": e.cost_comparability.astype(str).str.upper().isin(LIMITED_TOKENS),
        "b": e.cost_comparability_file.astype(str).str.upper().isin(LIMITED_TOKENS),
        "c": e.economic_quality_flag.astype(str).str.upper().isin(LIMITED_TOKENS)})
    e["limited_cost"] = flags.any(axis=1)
    return d, e, r


# ---------------------------------------------------------------- helpers
def normalize_weights(w):
    w = np.asarray(w, dtype=float)
    if (w < 0).any() or not np.isfinite(w).all() or w.sum() <= 0:
        return np.asarray(PROFILES["Balanced"], dtype=float)
    return w / w.sum()


def suitability_table(bundle, x: dict) -> pd.DataFrame:
    """Random Forest class probabilities for one input record (feature order from bundle)."""
    model, feats = bundle["model"], bundle["features"]
    row = pd.DataFrame([[float(x[f]) for f in feats]], columns=feats)
    probs = model.predict_proba(row)[0]
    return pd.DataFrame({"crop_id": [str(c).lower() for c in model.classes_],
                         "suitability": probs})


def minmax(s: pd.Series) -> pd.Series:
    lo, hi = float(s.min()), float(s.max())
    return pd.Series(0.5, index=s.index) if np.isclose(lo, hi) else (s - lo) / (hi - lo)


# ------------------------------------------------------------ main engine
def score_alternatives(e: pd.DataFrame, suit: pd.DataFrame, area: float, budget: float,
                       w, pshock: float = 0.0, cshock: float = 0.0,
                       include_limited: bool = False) -> pd.DataFrame:
    """Score and rank crops. Returns one row per crop; `rank` is NaN if not rankable."""
    ws, wp, wr = normalize_weights(w)
    t = e.merge(suit, on="crop_id", validate="one_to_one").copy()

    # --- economics (units: INR/kg, kg/ha, INR/ha) ---------------------------
    t["scenario_price"] = t.expected_price_inr_kg * (1 + pshock)
    t["scenario_cost"] = t.expected_cost_inr_ha * (1 + cshock)
    t["revenue_ha"] = t.expected_yield_kg_ha * t.scenario_price
    t["profit_ha"] = t.revenue_ha - t.scenario_cost
    t["roi_pct"] = 100.0 * t.profit_ha / t.scenario_cost
    t["total_cost"] = t.scenario_cost * area

    # --- normalisation over the comparable reference group ------------------
    ref = t["profit_ha"] if include_limited else t.loc[~t.limited_cost, "profit_ha"]
    pmin, pmax = float(ref.min()), float(ref.max())
    t["profit_norm"] = (0.5 if np.isclose(pmin, pmax)
                        else ((t.profit_ha - pmin) / (pmax - pmin)).clip(0, 1))
    t["profit_norm"] = t["profit_norm"].astype(float)
    t["risk_norm"] = t.risk_score.clip(0, 1)

    # --- additive weighted score -------------------------------------------
    t["suitability_contribution"] = ws * t.suitability
    t["profit_contribution"] = wp * t.profit_norm
    t["risk_penalty"] = wr * t.risk_norm
    t["decision_score"] = t.suitability_contribution + t.profit_contribution - t.risk_penalty
    # Constant shift by +w_r (does not change order): = ws*S + wp*P + wr*(1-R), range 0..1
    t["score_0_1"] = (t.decision_score + wr).clip(0, 1)

    # --- screening ----------------------------------------------------------
    t["budget_ok"] = t.total_cost <= budget
    t["comparable_ok"] = include_limited | ~t.limited_cost
    t["rankable"] = t.budget_ok & t.comparable_ok
    t["reason"] = np.select(
        [~t.budget_ok & ~t.comparable_ok, ~t.budget_ok, ~t.comparable_ok],
        ["Excluded: over budget AND limited cost comparability",
         "Excluded: estimated total cost exceeds budget",
         "Excluded by default: limited cost comparability (enable override to include)"],
        default="Passed screening")

    # --- ranking with explicit, deterministic tie handling -------------------
    t["_s"] = t.decision_score.round(9)
    t = t.sort_values(["rankable", "_s", "suitability", "crop_id"],
                      ascending=[False, False, False, True]).drop(columns="_s").reset_index(drop=True)
    t["rank"] = np.nan
    n = int(t.rankable.sum())
    if n:
        t.loc[t.rankable, "rank"] = np.arange(1, n + 1)
    return t


def weight_sensitivity(t: pd.DataFrame, w, n_sim: int = 500, seed: int = 42,
                       spread: float = 0.20) -> pd.DataFrame:
    """% of simulations in which each rankable crop ranks first (weights perturbed +/-spread)."""
    f = t[t.rankable]
    if f.empty:
        return pd.DataFrame(columns=["crop_id", "crop", "first_place_pct"])
    rng = np.random.default_rng(seed)
    base = normalize_weights(w)
    S, P, R = f.suitability.to_numpy(), f.profit_norm.to_numpy(), f.risk_norm.to_numpy()
    counts = np.zeros(len(f))
    for _ in range(n_sim):
        ww = np.maximum(1e-3, base * rng.uniform(1 - spread, 1 + spread, 3))
        ww = ww / ww.sum()
        counts[int(np.argmax(ww[0] * S + ww[1] * P - ww[2] * R))] += 1
    out = pd.DataFrame({"crop_id": f.crop_id.to_numpy(), "crop": f.crop.to_numpy(),
                        "first_place_pct": 100.0 * counts / n_sim})
    return out.sort_values("first_place_pct", ascending=False).reset_index(drop=True)


def shock_grid(e, suit, area, budget, w, include_limited, shocks=(-30, -20, -10, 0, 10, 20, 30)):
    """Rank-1 crop for every (price shock, cost shock) pair."""
    rows = []
    for ps in shocks:
        for cs in shocks:
            t = score_alternatives(e, suit, area, budget, w, ps / 100, cs / 100, include_limited)
            top = t[t.rankable]
            rows.append({"price_shock": ps, "cost_shock": cs,
                         "top_crop": top.iloc[0].crop if len(top) else "None feasible"})
    return pd.DataFrame(rows)


EXPORT_COLS = ["rank", "crop", "suitability", "scenario_price", "expected_yield_kg_ha", "scenario_cost",
               "revenue_ha", "profit_ha", "roi_pct", "total_cost", "risk_score", "profit_norm",
               "suitability_contribution", "profit_contribution", "risk_penalty",
               "decision_score", "score_0_1"]


def build_export(top: pd.DataFrame, run: dict, w, include_limited: bool) -> pd.DataFrame:
    """Top-K table for CSV download, with the run parameters recorded in the first column."""
    ws, wp, wr = normalize_weights(w)
    out = top[EXPORT_COLS].copy()
    out.insert(0, "run_parameters",
               f"area_ha={run['area']};budget_inr={run['budget']:.0f};price_shock={run['pshock']:+.0%};"
               f"cost_shock={run['cshock']:+.0%};weights={ws:.2f}/{wp:.2f}/{wr:.2f};"
               f"banana_override={include_limited}")
    return out
