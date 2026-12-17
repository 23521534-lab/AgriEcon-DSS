# 🌾 AgriEcon-DSS
### Agricultural Economic Decision Support System

**IS254 Project · Streamlit Research Prototype**

AgriEcon-DSS is an interactive decision-support dashboard that combines crop suitability evidence from a supplied Random Forest model with a historical economic baseline and a historical price-risk indicator. It demonstrates a transparent workflow for screening and comparing five crop alternatives.

> **Research prototype notice:** This application is for academic demonstration. It is not field-validated and must not be interpreted as a guarantee of crop performance or farm profitability.

---

## 1. Dashboard features

| Module | Function |
|---|---|
| Input Configuration | Enter soil and climate variables: N, P, K, temperature, humidity, pH and rainfall |
| Farm & Scenario Settings | Set cultivation area, total budget, price shock and cost shock |
| Decision Preference | Select Risk-averse, Balanced, Risk-seeking or custom criterion weights |
| Feasibility Screening | Check estimated total cost against budget and surface comparability limitations |
| Economic Comparison | Revenue, cost, profit and ROI per hectare, plus pairwise comparison |
| Price Risk | FAOSTAT producer-price-index risk proxy and its components |
| Top-K Recommendations | Rank eligible crop alternatives and explain each criterion contribution |
| Comparative Analysis | Compare two feasible alternatives across suitability, profit, ROI, risk and cost |
| Sensitivity Analysis | Perturb weights and inspect how often each crop ranks first |
| CSV Export | Download the current Top-K results |

## 2. Project structure

```text
AgriEcon_DSS_Streamlit/
│
├── app.py                         # Streamlit user interface
├── engine.py                      # Decision engine (pure Python, unit-tested)
├── tests/run_tests.py             # Test suite: python tests/run_tests.py
├── requirements.txt               # Reproducible Python dependencies
├── README.md                      # Project documentation
├── .gitignore                     # Files excluded from Git
│
├── data/
│   ├── dataset_a_5crops.csv
│   ├── economic_baseline_5crops.csv
│   ├── price_risk_5crops.csv
│   ├── economic_quality_5crops.csv
│   └── cost_comparability_5crops.csv
│
├── models/
│   └── suitability_random_forest_5crops.joblib
│
└── .streamlit/
    └── config.toml                # Streamlit theme and server settings
```

## 3. Current data and model scope

The packaged application uses the five-crop Random Forest and the five-crop economic data that were available together:

- Banana, Chickpea, Maize, Pigeonpea, Rice
- Model inputs (in this order): Nitrogen, Phosphorus, Potassium, Temperature, Humidity, pH_Value, Rainfall
- Model: `RandomForestClassifier` (500 trees, `class_weight="balanced"`, trained with scikit-learn 1.6.1)

The application refuses to run if the model's crop classes differ from the economic crop IDs.

> **Scope note.** An earlier packaging note mentioned a separate seven-crop / 22-class engine. That engine
> was **not** part of the files audited here, so this deployable prototype is limited to five crops.
> If the group's final report presents a larger model, the matching model file and economic tables must be
> added before demonstrating it as the group's full system.

## 5. Data interpretation and limitations

Please read these limitations before interpreting the dashboard:

1. **Suitability:** Random Forest class probabilities are model outputs and are not proof of biological feasibility or calibrated probabilities of successful cultivation.
2. **Yield:** The economic layer uses a historical yield baseline. The entered soil and climate values currently affect the suitability model only; they do not generate a new yield forecast.
3. **Profitability:** Profit is a scenario calculation based on historical baseline yield, price and cost. It is not a guaranteed or farm-specific profit forecast.
4. **Price risk:** The supplied price-risk score is a historical producer-price-index proxy for 2010–2024, not a farm-level price forecast.
5. **Banana comparability:** The project's audit flags Banana's cost data as `PARTIAL` comparability because its cost source/geography differs. Banana is excluded from ranking by default. It can be explicitly included for demonstration, with a warning.
6. **Sensitivity analysis:** The dashboard performs 500 deterministic weight perturbations (±20% per weight, followed by normalization). First-place frequency is a ranking-robustness diagnostic, not a probability of real-world success.
7. **Validation:** This packaged application has not been field-validated.

## 6. Run locally

### Requirements

- Python 3.11, 3.12 or 3.13 (all three tested)
- pip

### macOS / Linux

```bash
cd AgriEcon_DSS_Streamlit
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

### Windows PowerShell

```powershell
cd AgriEcon_DSS_Streamlit
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The terminal will display a local URL, normally:

```text
http://localhost:8501
```

## 7. Deploy on GitHub + Streamlit Community Cloud

### Step 1 — Create a GitHub repository

1. Sign in to GitHub.
2. Create a new repository, for example `AgriEcon-DSS`.
3. Choose Public if you want to deploy it using the normal Streamlit Community Cloud workflow.
4. Do not initialize the repository with another README if you are uploading this complete project.

### Step 2 — Upload the project files

1. Extract `AgriEcon_DSS_Streamlit.zip` on your computer.
2. Open the extracted `AgriEcon_DSS_Streamlit` folder.
3. Upload the **contents inside that folder** to the root of your GitHub repository.
4. Confirm that `app.py`, `requirements.txt`, `data/` and `models/` are visible at the repository root.
5. Do not upload your local `.venv` folder.

The repository root should look like this:

```text
AgriEcon-DSS/
├── app.py
├── requirements.txt
├── README.md
├── data/
├── models/
└── .streamlit/
```

### Step 3 — Deploy on Streamlit Community Cloud

1. Open https://share.streamlit.io/
2. Sign in using GitHub.
3. Select **Create app**.
4. Choose the `AgriEcon-DSS` repository and the branch you uploaded (usually `main`).
5. Set the Main file path to `app.py`.
6. In Advanced settings, choose Python 3.11 or 3.12.
7. Select **Deploy** and wait for the build to finish.

After deployment, Streamlit will provide a public app URL that you can share with your lecturer.

### Step 4 — Update the online demo

Whenever you update `app.py` or the data/model files and push the changes to the connected GitHub branch, Streamlit Community Cloud can rebuild the application from that repository.

## 8. Suggested lecturer demo flow

1. Open the dashboard and introduce the five available crop alternatives.
2. Enter a soil/climate profile and set the cultivation area and budget.
3. Run AgriEcon-DSS and explain the Random Forest suitability evidence.
4. Show the Top-K ranking and the weighted contribution of each criterion.
5. Change the budget to demonstrate feasibility screening.
6. Switch between risk profiles to demonstrate preference-sensitive ranking.
7. Compare two alternatives in the Comparative Analysis tab.
8. Show Sensitivity Analysis and explain the ranking-robustness interpretation.
9. Open the limitations section to explain the current research scope honestly.

---

## 9. Run the tests

```bash
python tests/run_tests.py
```

---

**AgriEcon-DSS · IS254 · Academic research prototype**
