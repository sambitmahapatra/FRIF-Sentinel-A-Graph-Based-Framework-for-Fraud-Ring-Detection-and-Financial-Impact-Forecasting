#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
frif_eda.py
----------
EDA & feature preparation for FRIF Sentinel.

- Outputs:
  - eda_out/train_prepared.parquet
  - eda_out/test_prepared.parquet
  - eda_out/train_nulls.csv, test_nulls.csv
  - eda_out/schema_final_columns.csv

Notebook-friendly API: run_eda_df(...)
CLI: run_eda(...)
"""
import argparse
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

RNG = 42

# --------------------------
# Helpers
# --------------------------

def read_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)

def savefig(fig, outpath: Path, title: str = None):
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)

def summarize_nulls(df: pd.DataFrame) -> pd.DataFrame:
    return df.isna().mean().sort_values(ascending=False).rename("null_pct").to_frame()

def detect_vxx_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if (c.startswith("V") or c.startswith("v")) and df[c].dtype != "O"]

def detect_idxx_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.startswith("id_") and df[c].dtype != "O"]

def to_datetime_from_dt(series: pd.Series, origin: str = "2017-12-01") -> pd.Series:
    try:
        base = pd.Timestamp(origin)
        return base + pd.to_timedelta(series.astype("float64"), unit="s")
    except Exception:
        return pd.to_datetime(series, errors="coerce")

def winsorize_series(s: pd.Series, lower_q=0.001, upper_q=0.999) -> pd.Series:
    lo, hi = s.quantile([lower_q, upper_q])
    return s.clip(lo, hi)

def rarity_counts(series: pd.Series) -> pd.Series:
    counts = series.value_counts(dropna=False)
    return series.map(counts)

def correlation_filter(df: pd.DataFrame, threshold: float = 0.95) -> List[str]:
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    if numeric_df.shape[1] == 0:
        return []
    corr = numeric_df.corr(numeric_only=True).abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    return [column for column in upper.columns if any(upper[column] > threshold)]

# --------------------------
# Core EDA
# --------------------------

def _run_eda_core(train_tr: pd.DataFrame,
                  test_tr: pd.DataFrame,
                  train_id: pd.DataFrame,
                  test_id: pd.DataFrame,
                  outdir: str = "eda_out",
                  dt_origin: str = "2017-12-01",
                  max_null: float = 0.90,
                  winsorize_amt: bool = False,
                  pca_vxx: bool = True,
                  pca_idxx: bool = True,
                  pca_components: int = 10,
                  drop_original_vxx: bool = False,
                  drop_original_idxx: bool = False,
                  corr_threshold: float = 0.95,
                  export_csv: bool = False) -> Dict[str, pd.DataFrame]:

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    figs_dir = outdir / "figs"
    figs_dir.mkdir(exist_ok=True)

    # Merge
    for df in (train_tr, test_tr, train_id, test_id):
        if "TransactionID" not in df.columns:
            raise ValueError("Missing TransactionID in one of the input DataFrames")
    train = train_tr.merge(train_id, on="TransactionID", how="left")
    test  = test_tr.merge(test_id, on="TransactionID", how="left")

    # Dtypes & time features
    if "TransactionDT" in train.columns:
        train["TransactionDT_ts"] = to_datetime_from_dt(train["TransactionDT"], origin=dt_origin)
        test["TransactionDT_ts"]  = to_datetime_from_dt(test["TransactionDT"], origin=dt_origin)
        for df in (train, test):
            # guard if to_datetime produced NaT
            df["hour"] = df["TransactionDT_ts"].dt.hour.fillna(-1).astype(int)
            df["dow"]  = df["TransactionDT_ts"].dt.dayofweek.fillna(-1).astype(int)
            df["day"]  = df["TransactionDT_ts"].dt.day.fillna(-1).astype(int)

    if "TransactionAmt" in train.columns:
        train["TransactionAmt"] = pd.to_numeric(train["TransactionAmt"], errors="coerce")
        test["TransactionAmt"]  = pd.to_numeric(test["TransactionAmt"], errors="coerce")
        if winsorize_amt:
            train["TransactionAmt_ws"] = winsorize_series(train["TransactionAmt"])
            test["TransactionAmt_ws"]  = winsorize_series(test["TransactionAmt"])

    # Nulls
    train_nulls = summarize_nulls(train)
    test_nulls  = summarize_nulls(test)
    train_nulls.to_csv(outdir / "train_nulls.csv")
    test_nulls.to_csv(outdir / "test_nulls.csv")

    # Drop high-null cols
    high_null_cols = train_nulls[train_nulls["null_pct"] >= max_null].index.tolist()
    train_reduced = train.drop(columns=high_null_cols, errors="ignore")
    test_reduced  = test.drop(columns=[c for c in high_null_cols if c in test.columns], errors="ignore")

    # PCA
    v_cols = detect_vxx_columns(train_reduced)
    id_cols = detect_idxx_columns(train_reduced)

    if pca_vxx and len(v_cols) > 0:
        pca_v = PCA(n_components=min(pca_components, len(v_cols)), random_state=RNG)
        v_train = train_reduced[v_cols].fillna(0.0).values
        v_test  = test_reduced[v_cols].reindex(columns=v_cols).fillna(0.0).values
        v_train_pca = pca_v.fit_transform(v_train)
        v_test_pca  = pca_v.transform(v_test)
        for i in range(v_train_pca.shape[1]):
            train_reduced[f"V_PCA_{i:02d}"] = v_train_pca[:, i]
            test_reduced[f"V_PCA_{i:02d}"]  = v_test_pca[:, i]
        if drop_original_vxx:
            train_reduced.drop(columns=v_cols, inplace=True, errors="ignore")
            test_reduced.drop(columns=v_cols, inplace=True, errors="ignore")

    if pca_idxx and len(id_cols) > 0:
        pca_i = PCA(n_components=min(pca_components, len(id_cols)), random_state=RNG)
        i_train = train_reduced[id_cols].fillna(0.0).values
        i_test  = test_reduced[id_cols].reindex(columns=id_cols).fillna(0.0).values
        i_train_pca = pca_i.fit_transform(i_train)
        i_test_pca  = pca_i.transform(i_test)
        for i in range(i_train_pca.shape[1]):
            train_reduced[f"ID_PCA_{i:02d}"] = i_train_pca[:, i]
            test_reduced[f"ID_PCA_{i:02d}"]  = i_test_pca[:, i]
        if drop_original_idxx:
            train_reduced.drop(columns=id_cols, inplace=True, errors="ignore")
            test_reduced.drop(columns=id_cols, inplace=True, errors="ignore")

    # Entity/rarity features
    for c in ["card1","card2","card3","card4","card5","card6"]:
        if c in train_reduced.columns:
            train_reduced[c] = train_reduced[c].astype(str)
        if c in test_reduced.columns:
            test_reduced[c] = test_reduced[c].astype(str)

    if "DeviceInfo" in train_reduced.columns:
        train_reduced["device_rarity"] = rarity_counts(train_reduced["DeviceInfo"])
        test_reduced["device_rarity"]  = rarity_counts(test_reduced["DeviceInfo"])

    if "TransactionAmt" in train_reduced.columns and "card1" in train_reduced.columns:
        proxy = train_reduced.groupby("card1")["TransactionAmt"].quantile(0.95).rename("card1_amt_p95")
        train_reduced = train_reduced.merge(proxy, on="card1", how="left")
        test_reduced  = test_reduced.merge(proxy, on="card1", how="left")
        train_reduced["amt_to_card95"] = train_reduced["TransactionAmt"] / (train_reduced["card1_amt_p95"] + 1e-6)
        test_reduced["amt_to_card95"]  = test_reduced["TransactionAmt"] / (test_reduced["card1_amt_p95"] + 1e-6)

    # Correlation filter
    to_drop_corr = correlation_filter(train_reduced, threshold=corr_threshold)
    train_final = train_reduced.drop(columns=to_drop_corr, errors="ignore")
    test_final  = test_reduced.drop(columns=[c for c in to_drop_corr if c in test_reduced.columns], errors="ignore")

    # Save outputs
    train_final.to_parquet(outdir / "train_prepared.parquet", index=False)
    test_final.to_parquet(outdir / "test_prepared.parquet", index=False)
    if export_csv:
        train_final.to_csv(outdir / "train_prepared.csv", index=False)
        test_final.to_csv(outdir / "test_prepared.csv", index=False)

    pd.Series(train_final.columns).to_csv(outdir / "schema_final_columns.csv", index=False, header=False)

    print("EDA complete. Outputs written to:", str(outdir))
    return {"train_final": train_final, "test_final": test_final}

# --------------------------
# Public API
# --------------------------

def run_eda(args):
    """File-path mode (CLI)."""
    train_tr = read_table(args.train_transaction)
    test_tr  = read_table(args.test_transaction)
    train_id = read_table(args.train_identity)
    test_id  = read_table(args.test_identity)
    return _run_eda_core(train_tr, test_tr, train_id, test_id,
                         outdir=args.outdir,
                         dt_origin=args.dt_origin,
                         max_null=args.max_null,
                         winsorize_amt=args.winsorize_amt,
                         pca_vxx=args.pca_vxx,
                         pca_idxx=args.pca_idxx,
                         pca_components=args.pca_components,
                         drop_original_vxx=args.drop_original_vxx,
                         drop_original_idxx=args.drop_original_idxx,
                         corr_threshold=args.corr_threshold,
                         export_csv=args.export_csv)

def run_eda_df(train_transaction: pd.DataFrame,
               train_identity: pd.DataFrame,
               test_transaction: pd.DataFrame,
               test_identity: pd.DataFrame,
               **kwargs):
    """Notebook mode: call directly with DataFrames."""
    return _run_eda_core(train_transaction, test_transaction,
                         train_identity, test_identity, **kwargs)

# --------------------------
# CLI
# --------------------------

def build_argparser():
    p = argparse.ArgumentParser(description="FRIF EDA & Feature Preparation")
    p.add_argument("--train_transaction", required=True)
    p.add_argument("--train_identity", required=True)
    p.add_argument("--test_transaction", required=True)
    p.add_argument("--test_identity", required=True)
    p.add_argument("--outdir", default="eda_out")
    p.add_argument("--dt_origin", default="2017-12-01")
    p.add_argument("--max_null", type=float, default=0.90)
    p.add_argument("--winsorize_amt", action="store_true")
    p.add_argument("--pca_vxx", action="store_true")
    p.add_argument("--pca_idxx", action="store_true")
    p.add_argument("--pca_components", type=int, default=10)
    p.add_argument("--drop_original_vxx", action="store_true")
    p.add_argument("--drop_original_idxx", action="store_true")
    p.add_argument("--corr_threshold", type=float, default=0.95)
    p.add_argument("--export_csv", action="store_true")
    return p

if __name__ == "__main__":
    parser = build_argparser()
    args = parser.parse_args()
    run_eda(args)
