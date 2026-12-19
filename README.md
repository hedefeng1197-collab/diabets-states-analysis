# Diabetes Statistical Analysis (Probability and Statistics project)

Statistical analysis of the **Diabetes Health Indicators Dataset** (Kaggle, CDC BRFSS 2015) in Python:
dataset exploration, descriptive statistics, probability, inferential statistics (confidence intervals, t-tests, chi-square, ANOVA, correlation),
visualizations and a final discussion. This is a statistics project, **not** a machine-learning project.
Statistical associations do not prove causation and must not be used for medical diagnosis.

**Group members:** *(write your names)*  |  **Course:** Probability and Statistics

## Repository structure
| File / folder | Purpose |
|---|---|
| `analysis.ipynb` | Core statistical notebook (release `v1.0-notebook`) |
| `app.py` | Interactive Streamlit GUI with 4 tabs (release `v2.0-gui`) |
| `requirements.txt` | Python packages |
| `dataset/` | Included Kaggle CSV (`diabetes_012_health_indicators_BRFSS2015.csv`, 253,680 rows × 22 cols) |
| `figures/` | Charts saved by the notebook |
| `results.json` | Key numbers saved by the notebook |
| `report.pdf` | Final report |
| `docs/screenshots/` | GUI screenshots / GIFs used below |

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
The Kaggle CSV (`diabetes_012_health_indicators_BRFSS2015.csv`) is already included inside `dataset/` — no manual upload needed.

## Run the notebook (v1.0)
```bash
jupyter notebook analysis.ipynb      # then Kernel > Restart & Run All
```

## Run the GUI (v2.0)
```bash
streamlit run app.py
```
Tabs: **1 Data Explorer** (preview, summary, variable selector, outlier/range filter), **2 Descriptive & Visuals** (histogram, box plot, bar chart, scatter plot, heatmap),
**3 Probability Calculator** (basic, joint, conditional, binomial, normal), **4 Hypothesis Testing Lab** (alpha 0.01/0.05/0.10; t-tests, ANOVA, chi-square, Pearson/Spearman with live p-value interpretation).

![Data Explorer](docs/screenshots/tab1_data_explorer.png)
![Descriptive and visuals](docs/screenshots/tab2_visuals.png)
![Probability calculator](docs/screenshots/tab3_probability.png)
![Hypothesis testing lab](docs/screenshots/tab4_hypothesis_lab.png)

## Branches and releases
`main` is always clean. Work happens in `feature/eda-descriptive`, `feature/probability-inferential` and `feature/gui-app`, merged through Pull Requests.
Tags: `v1.0-notebook` (core notebook) and `v2.0-gui` (GUI release).

## Limitations
Self-reported survey data, cross-sectional design (no causation), binary diabetes label merges prediabetes and diabetes, survey weights ignored. See the report for details.
