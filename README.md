# Predicting Sales from Influencer Campaign Data

Estimate units sold from influencer-campaign attributes, find which levers matter, and ship a pipeline that turns **messy raw exports** into predictions with an uncertainty range and row-level data-quality flags.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-Ridge-f7931e) ![LightGBM](https://img.shields.io/badge/LightGBM-challenger-2a78d6) ![XGBoost](https://img.shields.io/badge/XGBoost-challenger-eb6834)

![Case study walk-through](assets/walkthrough.gif)

[Watch the 40-second walk-through (MP4)](assets/walkthrough.mp4): problem, key findings, charts and recommendations.

## TL;DR
- **10,000 campaigns** (8,000 labelled, 2,000 to score) with currency and percent text, follower counts recorded in thousands, impossible values and missing fields.
- **20% hold-out locked away before looking at a single sales number.** Every decision uses repeated 5×3 cross-validation on the other 6,400 rows.
- **Final model: Ridge regression on 4 cleaned inputs.** CV R² 0.485 ± 0.022, RMSE 2,012 ± 50 units (nested CV agrees). **Hold-out R² 0.52, RMSE ≈ 1,950**, vs ≈ 2,800 for "predict the average" (about 30% less error).
- Tuned XGBoost, LightGBM, random forest and KNN never beat it on any of 15 folds; learning curves show the ceiling is the **information in the data, not the algorithm**.
- **Drivers:** followers (+50 units per 1k, ~58% of explained variation) > ad spend (+0.79 units per £, ~35%) > content quality (+190 per point, ~6%) > engagement (~1%). Straight-line and additive, **no diminishing returns** within £1k–£10k spend and 20k–200k followers.
- Every forecast ships with an **empirical 90% range (≈ ±3,300 units)**; hold-out coverage 90.1%, checked by segment.

![levers](assets/sales_levers.png)

## Approach
| Step | What was done |
|---|---|
| Cleaning | One reusable `clean_campaign_data()` for train, test and future exports: parses `£`/`%`/`k` text, rescales follower counts recorded in thousands (tested against "treat as missing" in CV), nulls impossible values, records a per-row reason **before** overwriting anything |
| Hold-out hygiene | Checked the hold-out holds its fair share of every data problem; the split seed was changed because seed 42 put all 160 missing-follower rows in the hold-out |
| EDA for decisions | Decile plots, top vs bottom quartile, interaction heatmaps, diminishing-returns test; `Notes` and timing dropped after ANOVA showed no effect |
| Modelling | Mean baseline → linear family → trees, boosting and KNN, all on the same 15 folds; tuning per model, then **nested CV** to remove tuning optimism |
| Evaluation | Fold-by-fold consistency, learning curves, residual diagnostics, error by follower and spend band, interval coverage by segment |
| Deployment | `predict_sales()` → prediction ± 90% range + `data_issues`, `out_of_range`, `review_flag`; pipeline saved with `joblib` and verified by scoring in a **fresh Python process**; train-vs-test drift check (KS tests) |

![models](assets/model_comparison.png)

## Business recommendations
| Input | Fitted association | Recommendation |
|---|---|---|
| Followers | ≈ +50 units per 1,000 followers | Make reach the first filter when shortlisting creators |
| Ad spend | ≈ +0.79 units per £ (≈ £1.26 per unit) | Test "spend more when unit margin > £1.26" in a randomised budget test; don't extrapolate above £10k |
| Content quality | ≈ +190 units per point | Pay a modest premium for strong creative |
| Engagement rate | small | Don't pay extra for engagement alone |

These are associations in historical campaigns, not measured causal returns. Use the model to compare creators and budgets **before** contracting, and plan on the range rather than the single number.

## Repository structure
```
notebooks/campaign_sales_prediction.ipynb   # full analysis, executed end to end
src/campaign_pipeline.py                     # cleaning + feature code used by the saved pipeline
models/campaign_sales_model.joblib           # fitted pipeline + 90% interval, ranges and library versions
data/README.md                               # where the CSVs go
assets/                                      # charts used here
```

## How to run
```bash
pip install -r requirements.txt
# put messy_train_data.csv and messy_test_data.csv in data/ (see data/README.md)
cd notebooks && jupyter nbconvert --execute --to notebook campaign_sales_prediction.ipynb
```
Runs in about a minute on a laptop CPU. It also runs unchanged in Google Colab.

## Score new campaigns without re-running the notebook
```python
import sys, joblib, pandas as pd
sys.path.insert(0, 'src')            # so the saved pipeline can import campaign_pipeline
artefact = joblib.load('models/campaign_sales_model.joblib')
print(list(artefact))   # ['model', 'interval', 'train_ranges', 'range_tolerance', 'rules', 'features', 'versions']
```
The notebook's `predict_sales()` (Section F.4) wraps this with cleaning, ranges and quality flags.

## Limitations
- About half the variation in sales is not explained by the four inputs; product, price, season or audience data would be needed to go further.
- Effects are associations; budget rules need a controlled experiment before they become policy.
