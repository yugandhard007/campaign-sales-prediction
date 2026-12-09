"""Campaign sales prediction pipeline: cleaning, features and scoring. Generated from the case-study notebook."""

import warnings

import numpy as np

import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin



MISSING_TOKENS = {'', 'nan', 'NULL', 'n/a', 'None', '?', '-', 'N/A', 'none', 'NA', 'null', 'NaN'}

COLUMN_MAP = {'Followers': 'followers', 'EngagementRate (%)': 'engagement_rate', 'AdSpend (GBP)': 'ad_spend', 'ContentQuality': 'content_quality', 'Sales (Units)': 'sales', 'ID': 'id', 'Timestamp': 'timestamp', 'Notes': 'notes'}

RULES = {'followers_thousands_below': 1000, 'followers_min': 1000, 'followers_max': 10000000, 'engagement_range': (0, 100), 'adspend_range': (0, 100000), 'quality_range': (1, 10)}

RAW_INPUT_COLUMNS = ['Followers', 'EngagementRate (%)', 'AdSpend (GBP)', 'ContentQuality', 'ID', 'Timestamp', 'Notes']



def to_number(series):
    # Turn messy numeric text into floats: strips £ $ € % commas and spaces,
    # understands k/m suffixes ("12k" -> 12000), and maps missing tokens to NaN.
    s = series.astype(str).str.strip()
    s = s.where(~s.isin(MISSING_TOKENS), None)
    s = s.str.replace(r"[£$€,%\s]", "", regex=True).str.lower()
    mult = np.where(s.str.endswith("k", na=False), 1e3, np.where(s.str.endswith("m", na=False), 1e6, 1.0))
    s = s.str.rstrip("km")
    return pd.to_numeric(s, errors="coerce") * mult

def clean_campaign_data(df_raw, rules=RULES, verbose=True, drop_bad_target=True):
    # Clean one raw campaign export. Works on train, test or future data (the target is optional).
    # drop_bad_target=False (used at prediction time) keeps every input row, so output length == input length.
    # Returns (clean_df, log): clean_df carries a per-row `data_issues` string (reasons, recorded BEFORE
    # values are overwritten) plus `n_missing_inputs` / `n_invalid_inputs`; log counts every change.
    df = df_raw.copy()
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=COLUMN_MAP)
    qc = pd.DataFrame(index=df.index)          # one boolean column per issue type
    FEATURES = ["followers", "engagement_rate", "ad_spend", "content_quality"]

    # 1) formats -> numbers (handles £, %, commas, k/m suffixes, text placeholders)
    for col in FEATURES + ["sales"]:
        if col not in df:
            df[col] = np.nan                   # tolerate a missing column: all-missing, flagged below
        raw_txt = df[col].astype(str).str.strip()
        df[col] = to_number(df[col])
        if col in FEATURES:
            qc[f"{col}_missing"] = raw_txt.isin(MISSING_TOKENS)                 # blank / None / N/A / nan ...
            qc[f"{col}_unparseable"] = df[col].isna() & ~qc[f"{col}_missing"]   # text that isn't a number at all

    # 2) followers recorded in thousands -> scale up (an ASSUMPTION; every affected row is flagged)
    qc["followers_unit_corrected"] = df["followers"] < rules["followers_thousands_below"]
    df.loc[qc["followers_unit_corrected"], "followers"] *= 1_000

    # 3) impossible values -> NaN, with the reason kept per row (imputed later inside the model pipeline)
    def invalidate(col, mask, flag):
        qc[flag] = mask.fillna(False)
        df.loc[qc[flag], col] = np.nan

    invalidate("followers", df["followers"] < rules["followers_min"], "followers_invalid_low")
    invalidate("followers", df["followers"] > rules["followers_max"], "followers_invalid_high")
    lo, hi = rules["engagement_range"]
    invalidate("engagement_rate", ~df["engagement_rate"].between(lo, hi) & df["engagement_rate"].notna(), "engagement_rate_invalid")
    lo, hi = rules["adspend_range"]
    invalidate("ad_spend", ~df["ad_spend"].between(lo, hi) & df["ad_spend"].notna(), "ad_spend_invalid")
    lo, hi = rules["quality_range"]
    invalidate("content_quality", ~df["content_quality"].between(lo, hi) & df["content_quality"].notna(), "content_quality_invalid")

    # 4) text + dates
    if "notes" in df:
        df["notes"] = df["notes"].astype(str).str.strip().replace(list(MISSING_TOKENS), "Missing")
    if "timestamp" in df:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")    # pandas warns when dates have mixed/unknown formats; coerce handles it
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        qc["timestamp_unparseable"] = df["timestamp"].isna()

    # 5) per-row summary + log
    invalid_cols = [c for c in qc.columns if c.endswith("_invalid") or "_invalid_" in c or c.endswith("_unparseable")]
    df["n_missing_inputs"] = qc[[f"{c}_missing" for c in FEATURES]].sum(axis=1).astype(int)
    df["n_invalid_inputs"] = qc[[c for c in invalid_cols if not c.startswith("timestamp")]].sum(axis=1).astype(int)
    df["data_issues"] = qc.apply(lambda r: ";".join(qc.columns[r.values.astype(bool)]), axis=1)
    log = {k: int(v) for k, v in qc.sum().items()}

    # 6) training only: drop rows with no usable target (cannot learn from them)
    if drop_bad_target:
        bad_target = df["sales"].isna() | (df["sales"] <= 0)
        log["sales: rows dropped (missing/<=0 target)"] = int(bad_target.sum())
        df = df.loc[~bad_target]               # original index kept, so dev/hold-out row ids still apply
    else:
        df = df.drop(columns="sales") if df["sales"].isna().all() else df

    if verbose:
        print(pd.Series(log, name="rows affected").to_string())
    return df, log

class CampaignFeatures(BaseEstimator, TransformerMixin):
    # Turns a *cleaned* campaign frame into model features.
    # fit()       learns the median of each base feature (training fold only -> no leakage)
    # transform() adds optional missing-flags, imputes with the learned medians, then adds
    #             optional engineered features. Every option is a constructor argument, so
    #             GridSearchCV / cross_validate can switch features on and off.
    BASE = ["followers", "engagement_rate", "ad_spend", "content_quality"]

    def __init__(self, log_terms=False, interactions=False, missing_flags=False, calendar=False):
        self.log_terms, self.interactions = log_terms, interactions
        self.missing_flags, self.calendar = missing_flags, calendar

    def fit(self, X, y=None):
        self.medians_ = X[self.BASE].median()
        return self

    def transform(self, X):
        out = pd.DataFrame(index=X.index)
        for col in self.BASE:
            if self.missing_flags:
                out[f"{col}_was_missing"] = X[col].isna().astype(int)
            out[col] = X[col].fillna(self.medians_[col])
        if self.log_terms:
            out["log_followers"] = np.log1p(out["followers"])
            out["log_ad_spend"] = np.log1p(out["ad_spend"])
        if self.interactions:
            out["engaged_audience"] = out["followers"] * out["engagement_rate"] / 100
            out["spend_per_1k_followers"] = out["ad_spend"] / out["followers"] * 1_000
        if self.calendar:
            ts = X["timestamp"] if "timestamp" in X else pd.Series(pd.NaT, index=X.index)
            out["year"] = ts.dt.year.fillna(ts.dt.year.median() if ts.notna().any() else 2022)
            out["weekday"] = ts.dt.dayofweek.fillna(3)
        self.feature_names_ = list(out.columns)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)

def score_campaigns(raw_df, model, interval, train_ranges, tolerance=0.05):
    # Core scoring routine with NO hidden globals (so it can live in a module and be reused unchanged).
    # raw_df: any messy export. Returns a DataFrame with one row per input row.
    df = raw_df.copy()
    df.columns = [c.strip() for c in df.columns]
    for col in RAW_INPUT_COLUMNS:                          # tolerate missing columns
        if col not in df.columns and COLUMN_MAP.get(col) not in df.columns:
            df[col] = ""
    df = df.astype(str)                                    # cleaning expects raw text, exactly like training
    clean, log = clean_campaign_data(df, verbose=False, drop_bad_target=False)
    feats = list(train_ranges)
    pred = model.predict(clean[feats])

    # Out-of-range check on VALID values only (invalid ones were already caught and named by the cleaner)
    range_issue = pd.Series("", index=clean.index)
    for c, (lo, hi) in train_ranges.items():
        range_issue = range_issue + np.where(clean[c] < lo * (1 - tolerance), f"{c}<train_min;", "")
        range_issue = range_issue + np.where(clean[c] > hi * (1 + tolerance), f"{c}>train_max;", "")

    out = pd.DataFrame({
        "id": clean["id"].values,
        "predicted_sales": np.round(pred).astype(int),
        "lower_90": np.round(pred + interval[0]).astype(int),
        "upper_90": np.round(pred + interval[1]).astype(int),
        "n_missing_inputs": clean["n_missing_inputs"].values,
        "n_invalid_inputs": clean["n_invalid_inputs"].values,
        "unit_corrected": clean["data_issues"].str.contains("followers_unit_corrected").values,
        "out_of_range": (range_issue != "").values,
        "data_issues": (clean["data_issues"] + ";" + range_issue).str.strip(";").str.replace(";;", ";").values,
    })
    out["review_flag"] = (out["n_invalid_inputs"] > 0) | out["out_of_range"] | (out["n_missing_inputs"] >= 2)
    return out, log

def predict_from_artefact(artefact, raw_df):

    return score_campaigns(raw_df, artefact['model'], artefact['interval'], artefact['train_ranges'], artefact['range_tolerance'])