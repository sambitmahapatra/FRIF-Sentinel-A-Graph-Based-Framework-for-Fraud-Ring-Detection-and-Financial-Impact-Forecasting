#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
frif_forecast.py
----------------
Financial Impact Forecasting for FRIF Sentinel (2025).

This module performs system-level and ring-level financial loss forecasting
based on transaction risk scores and detected fraud rings.

Modules:
---------
1. System-wide forecast (Prophet + Naive Baseline)
2. Ring-level forecast (LightGBM regression, 30 & 90-day horizons)

Outputs:
---------
- forecast_out/overall_forecast.parquet
- forecast_out/overall_forecast_baseline.parquet
- forecast_out/ring_forecast.parquet
- forecast_out/meta.json
"""

import argparse
import json
from pathlib import Path
import pandas as pd
import lightgbm as lgb
from prophet import Prophet
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr
import numpy as np

# --------------------------------------------------
# Global Configuration
# --------------------------------------------------

CARD_COLS = ["card1", "card2", "card3", "card4", "card5", "card6"]

# --------------------------------------------------
# Helper Functions
# --------------------------------------------------

def ensure_outdir(outdir: str) -> Path:
    """Ensure the output directory exists."""
    p = Path(outdir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def to_ts(series: pd.Series) -> pd.Series:
    """Ensure a series is converted to datetime."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series, errors="coerce")


def make_card_key_df(df: pd.DataFrame) -> pd.Series:
    """Create a unique card key identifier."""
    if "card_key" in df.columns:
        return df["card_key"]
    for c in CARD_COLS:
        if c not in df.columns:
            df[c] = ""
    return df[CARD_COLS].astype(str).agg("||".join, axis=1)


def build_txn_meta(train_path: str, test_path: str) -> pd.DataFrame:
    """Combine train/test metadata and ensure datetime consistency."""
    cols_wanted = ["TransactionID", "TransactionAmt", "isFraud",
                   "TransactionDT_ts", "TransactionDT"] + CARD_COLS

    def load_select(path):
        df = pd.read_parquet(path)
        keep = [c for c in cols_wanted if c in df.columns]
        df = df[keep].copy()
        if "TransactionDT_ts" not in df.columns:
            if "TransactionDT" in df.columns:
                df["TransactionDT_ts"] = to_ts(df["TransactionDT"])
            else:
                df["TransactionDT_ts"] = pd.NaT
        df["card_key"] = make_card_key_df(df)
        return df[["TransactionID", "TransactionDT_ts", "TransactionAmt", "isFraud", "card_key"]]

    train_df = load_select(train_path)
    test_df = load_select(test_path)
    return pd.concat([train_df, test_df], ignore_index=True)


def attach_meta_and_loss(txn_scores: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Attach metadata and compute LossAmt (fraud loss amount)."""
    meta_dedup = meta.drop_duplicates(subset=["TransactionID"])
    df = txn_scores.merge(meta_dedup, on="TransactionID", how="left")
    if "LossAmt" not in df.columns:
        df["LossAmt"] = df["isFraud"].fillna(0).astype(int) * pd.to_numeric(df["TransactionAmt"], errors="coerce").fillna(0.0)
    if "TransactionDT_ts" not in df.columns or df["TransactionDT_ts"].isna().all():
        raise KeyError("TransactionDT_ts missing after meta merge")
    df["TransactionDT_ts"] = pd.to_datetime(df["TransactionDT_ts"], errors="coerce")
    return df

# --------------------------------------------------
# System-wide Forecast (Prophet + Naive Baseline)
# --------------------------------------------------

def seasonal_naive_forecast(daily: pd.DataFrame, horizon_days: int = 90) -> pd.DataFrame:
    """
    Simple baseline: repeat the last observed daily value for the next `horizon_days`.
    Compatible with all pandas versions (no 'closed' argument).
    """
    if daily.empty:
        return pd.DataFrame({"ds": [], "yhat": []})

    # Ensure last date is datetime
    last_row = daily.iloc[-1]
    try:
        last_ds = pd.to_datetime(last_row["ds"])
    except Exception:
        last_ds = pd.Timestamp.now()

    last_value = float(last_row["y"])

    # Start from next calendar day
    start_date = last_ds + pd.Timedelta(days=1)
    # Create range safely
    future_dates = pd.date_range(start=start_date, periods=horizon_days, freq="D")

    return pd.DataFrame({"ds": future_dates, "yhat": [last_value] * len(future_dates)})


def system_forecast(txn_scores_with_meta: pd.DataFrame, horizon_days: int = 90):
    """
    Prophet forecast for aggregated daily LossAmt, plus naive baseline.
    Returns (prophet_forecast_df, naive_baseline_df)
    """
    daily = (txn_scores_with_meta.groupby("TransactionDT_ts")["LossAmt"]
             .sum().reset_index()
             .rename(columns={"TransactionDT_ts": "ds", "LossAmt": "y"})
             .dropna(subset=["ds"])
             .sort_values("ds"))

    if daily.empty or daily["y"].sum() == 0:
        empty = pd.DataFrame({"ds": [], "yhat": [], "yhat_lower": [], "yhat_upper": []})
        return empty, pd.DataFrame({"ds": [], "yhat": []})

    daily["ds"] = pd.to_datetime(daily["ds"], errors="coerce")
    daily = daily.dropna(subset=["ds"]).sort_values("ds")

    m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=False)
    m.fit(daily)

    future = m.make_future_dataframe(periods=horizon_days, freq="D")
    fc = m.predict(future)[["ds", "yhat", "yhat_lower", "yhat_upper"]]

    naive = seasonal_naive_forecast(daily, horizon_days=horizon_days)
    return fc, naive

# --------------------------------------------------
# Ring-Level Forecast (LightGBM)
# --------------------------------------------------

def ring_forecast(ring_summary: pd.DataFrame,
                  txn_scores_with_meta: pd.DataFrame,
                  membership: pd.DataFrame,
                  horizon_days: list = [30, 90]) -> pd.DataFrame:
    """
    Ring-level fraud loss forecast using LightGBM regression.
    Predicts 30-day and 90-day projected loss for each detected fraud ring.

    Parameters
    ----------
    ring_summary : pd.DataFrame
        Summary statistics per detected fraud ring.
    txn_scores_with_meta : pd.DataFrame
        Transaction-level data merged with fraud scores, timestamps, and losses.
    membership : pd.DataFrame
        Mapping of nodes (cards, emails, devices) to detected rings.
    horizon_days : list
        Forecast horizons in days. Default: [30, 90].

    Returns
    -------
    pd.DataFrame
        Forecasted losses for each ring across the specified horizons.
    """

    # Map cards to rings
    txn2ring = membership.loc[membership["node_id"].str.startswith("card:"), ["node_id", "ring_id"]].copy()
    txn2ring["card_key"] = txn2ring["node_id"].str.replace("card:", "", regex=False)

    # Merge transactions with ring membership
    df = txn_scores_with_meta.merge(txn2ring, on="card_key", how="left").dropna(subset=["ring_id"])
    if df.empty:
        return pd.DataFrame(columns=["ring_id"] + [f"forecast_loss_{h}d" for h in horizon_days])

    # Aggregate loss per ring per day
    daily_ring = df.groupby(["ring_id", "TransactionDT_ts"])["LossAmt"].sum().reset_index()
    daily_ring = daily_ring.dropna(subset=["TransactionDT_ts"])

    if daily_ring.empty:
        return pd.DataFrame(columns=["ring_id"] + [f"forecast_loss_{h}d" for h in horizon_days])

    # Compute recent historical losses as features
    latest_date = daily_ring["TransactionDT_ts"].max()
    feat_rows = []
    for rid, group in daily_ring.groupby("ring_id"):
        feats = {"ring_id": rid}
        for h in horizon_days:
            cutoff = latest_date - pd.Timedelta(days=h)
            feats[f"loss_past_{h}d"] = group.loc[group["TransactionDT_ts"] >= cutoff, "LossAmt"].sum()
        feat_rows.append(feats)

    # Merge with ring summary
    ring_feats = pd.DataFrame(feat_rows)
    feats = ring_summary.merge(ring_feats, on="ring_id", how="left").fillna(0)

    # Prepare results container
    results = feats[["ring_id"]].copy()

    # Train a regression model for each forecast horizon
    for h in horizon_days:
        y = feats[f"loss_past_{h}d"]
        drop_cols = ["ring_id", f"loss_past_{h}d"]
        X = feats.drop(columns=[c for c in drop_cols if c in feats.columns])

        # Handle trivial cases
        if (y.sum() == 0) or (X.shape[1] == 0) or (X.nunique().sum() == 0):
            results[f"forecast_loss_{h}d"] = 0.0
            continue

        # Train/validation split
        X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=42)

        # Prepare LightGBM datasets
        dtr = lgb.Dataset(X_tr, label=y_tr)
        dva = lgb.Dataset(X_va, label=y_va)

        # LightGBM model
        model = lgb.train(
            {"objective": "regression", "metric": "rmse", "verbosity": -1,
             "seed": 42, "num_leaves": 31, "min_data_in_leaf": 10},
            dtr,
            valid_sets=[dva],
            num_boost_round=300,
            callbacks=[
                lgb.early_stopping(stopping_rounds=30, verbose=False),
                lgb.log_evaluation(period=50)
            ]
        )

        # Predict using best iteration
        results[f"forecast_loss_{h}d"] = model.predict(X, num_iteration=model.best_iteration)

    # ✅ Ensure no negative financial losses (regression artifact fix)
    for h in horizon_days:
        results[f"forecast_loss_{h}d"] = results[f"forecast_loss_{h}d"].clip(lower=0)

    return results


# --------------------------------------------------
# Core Runner
# --------------------------------------------------

def run_forecast(txn_scores_path="detect_out/transaction_scores.parquet",
                 ring_summary_path="rings_out/ring_summary.parquet",
                 ring_membership_path="rings_out/ring_membership.parquet",
                 train_labels_path="eda_out/train_prepared.parquet",
                 test_labels_path="eda_out/test_prepared.parquet",
                 outdir="forecast_out"):
    """
    Complete forecasting pipeline combining:
    - System-wide Prophet + baseline
    - Ring-level LightGBM regression
    """
    outdir_p = ensure_outdir(outdir)

    txn_scores = pd.read_parquet(txn_scores_path)
    ring_summary = pd.read_parquet(ring_summary_path)
    membership = pd.read_parquet(ring_membership_path)

    meta = build_txn_meta(train_labels_path, test_labels_path)
    txn_full = attach_meta_and_loss(txn_scores, meta)

    # 1. System Forecast
    fc, naive = system_forecast(txn_full, horizon_days=90)
    fc.to_parquet(outdir_p / "overall_forecast.parquet", index=False)
    naive.to_parquet(outdir_p / "overall_forecast_baseline.parquet", index=False)

    # 2. Ring Forecast
    forecast_rings = ring_forecast(ring_summary, txn_full, membership, horizon_days=[30, 90])
    forecast_rings.to_parquet(outdir_p / "ring_forecast.parquet", index=False)

    # 3. Metadata Record
    meta_j = {
        "txn_scores_path": txn_scores_path,
        "ring_summary_path": ring_summary_path,
        "ring_membership_path": ring_membership_path,
        "train_labels_path": train_labels_path,
        "test_labels_path": test_labels_path
    }
    (outdir_p / "meta.json").write_text(json.dumps(meta_j, indent=2))

    print(f"✅ Forecasting complete. Outputs in: {outdir_p}")
    return {"overall": fc, "rings": forecast_rings, "naive": naive}

def get_validation_metrics(txn_scores_path="detect_out_02/transaction_scores.parquet",
                           ring_summary_path="rings_out_02/ring_summary.parquet",
                           ring_membership_path="rings_out_02/ring_membership.parquet",
                           train_labels_path="eda_out_02/train_prepared.parquet",
                           test_labels_path="eda_out_02/test_prepared.parquet",
                           horizon_days=[90]):
    """
    Calculate validation metrics (RMSE, R2, Pearson r) for the ring forecasting model.
    Replicates the data prep and splitting logic to evaluate on the hold-out set.
    """
    txn_scores = pd.read_parquet(txn_scores_path)
    ring_summary = pd.read_parquet(ring_summary_path)
    membership = pd.read_parquet(ring_membership_path)
    meta = build_txn_meta(train_labels_path, test_labels_path)
    txn_full = attach_meta_and_loss(txn_scores, meta)
    
    # Map cards to rings
    txn2ring = membership.loc[membership["node_id"].str.startswith("card:"), ["node_id", "ring_id"]].copy()
    txn2ring["card_key"] = txn2ring["node_id"].str.replace("card:", "", regex=False)
    df = txn_full.merge(txn2ring, on="card_key", how="left").dropna(subset=["ring_id"])
    
    if df.empty:
        return {}

    daily_ring = df.groupby(["ring_id", "TransactionDT_ts"])["LossAmt"].sum().reset_index()
    daily_ring = daily_ring.dropna(subset=["TransactionDT_ts"])
    
    latest_date = daily_ring["TransactionDT_ts"].max()
    feat_rows = []
    for rid, group in daily_ring.groupby("ring_id"):
        feats = {"ring_id": rid}
        for h in horizon_days:
            cutoff = latest_date - pd.Timedelta(days=h)
            feats[f"loss_past_{h}d"] = group.loc[group["TransactionDT_ts"] >= cutoff, "LossAmt"].sum()
        feat_rows.append(feats)
        
    ring_feats = pd.DataFrame(feat_rows)
    feats = ring_summary.merge(ring_feats, on="ring_id", how="left").fillna(0)
    
    metrics = {}
    for h in horizon_days:
        y = feats[f"loss_past_{h}d"]
        drop_cols = ["ring_id", f"loss_past_{h}d"]
        X = feats.drop(columns=[c for c in drop_cols if c in feats.columns])
        
        if (y.sum() == 0) or (X.shape[1] == 0):
            continue
            
        X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=42)
        
        dtr = lgb.Dataset(X_tr, label=y_tr)
        dva = lgb.Dataset(X_va, label=y_va)
        
        model = lgb.train(
            {"objective": "regression", "metric": "rmse", "verbosity": -1, "seed": 42},
            dtr, valid_sets=[dva], num_boost_round=300,
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)]
        )
        
        y_pred = model.predict(X_va, num_iteration=model.best_iteration)
        y_pred = np.clip(y_pred, 0, None)
        
        from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
        
        rmse = mean_squared_error(y_va, y_pred, squared=False)
        mae = mean_absolute_error(y_va, y_pred)
        mape = mean_absolute_percentage_error(y_va, y_pred)
        r2 = r2_score(y_va, y_pred)
        corr, _ = pearsonr(y_va, y_pred)
        
        metrics[h] = {"RMSE": rmse, "MAE": mae, "MAPE": mape, "R2": r2, "Pearson_r": corr, "y_true": y_va.tolist(), "y_pred": y_pred.tolist()}
        
    return metrics

# --------------------------------------------------
# CLI Support
# --------------------------------------------------

def build_argparser():
    p = argparse.ArgumentParser(description="FRIF Financial Forecasting Module")
    p.add_argument("--txn_scores", default="detect_out/transaction_scores.parquet")
    p.add_argument("--ring_summary", default="rings_out/ring_summary.parquet")
    p.add_argument("--ring_membership", default="rings_out/ring_membership.parquet")
    p.add_argument("--train_labels", default="eda_out/train_prepared.parquet")
    p.add_argument("--test_labels", default="eda_out/test_prepared.parquet")
    p.add_argument("--outdir", default="forecast_out")
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    run_forecast(
        txn_scores_path=args.txn_scores,
        ring_summary_path=args.ring_summary,
        ring_membership_path=args.ring_membership,
        train_labels_path=args.train_labels,
        test_labels_path=args.test_labels,
        outdir=args.outdir
    )
