#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
frif_eval.py
------------
Evaluation utilities for FRIF Sentinel.

- Rolling-origin validation for transaction-level predictions
- Precision@k, Lift@k, ROC, PR, F1
- Export failure cases (FP/FN)
- Baseline comparisons
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit

RNG = 42

def ensure_outdir(outdir: str) -> Path:
    p = Path(outdir)
    p.mkdir(parents=True, exist_ok=True)
    return p

def precision_at_k(scores, labels, pct):
    n = len(scores)
    k = max(1, int(np.ceil(n * pct)))
    order = np.argsort(-scores)
    topk = labels[order][:k]
    return float(topk.mean())

def lift_at_k(scores, labels, pct):
    p = precision_at_k(scores, labels, pct)
    base = float(labels.mean())
    return p / base if base > 0 else np.nan

def evaluate_detection(train_df, test_df, txn_scores, node_scores, outdir="eval_out", time_col="TransactionDT_ts", y_col="isFraud"):
    outdir_p = ensure_outdir(outdir)
    # merge txn scores with labels (train)
    txn_scores = txn_scores.copy()
    # attach labels from train/test
    meta = pd.concat([train_df[[ "TransactionID", time_col, y_col]].copy(), test_df[[ "TransactionID", time_col, y_col]].copy()], ignore_index=True)
    txn_full = txn_scores.merge(meta, on="TransactionID", how="left")

    report = {}
    # if no test labels, do internal time-based validation on train
    if txn_full[y_col].isna().all():
        report["note"] = "labels missing"
        print("⚠️ No labels found in txn_scores merge.")
        return report

    # Transaction-level overall
    train_mask = txn_full["split"] == "train"
    y_train = txn_full.loc[train_mask, y_col].fillna(0).astype(int).values
    scores_train = txn_full.loc[train_mask, "txn_risk"].values
    try:
        auc = roc_auc_score(y_train, scores_train)
        ap = average_precision_score(y_train, scores_train)
    except Exception:
        auc = ap = float("nan")
    f1 = f1_score(y_train, (scores_train > 0.5).astype(int))
    prec = precision_score(y_train, (scores_train > 0.5).astype(int))
    rec = recall_score(y_train, (scores_train > 0.5).astype(int))
    report["txn_train"] = {"auc": auc, "prauc": ap, "f1": f1, "precision": prec, "recall": rec}

    # Precision@k and lift
    for pct in [0.01, 0.05, 0.1, 0.2]:
        report["txn_train"][f"precision@{int(pct*100)}pct"] = precision_at_k(scores_train, y_train, pct)
        report["txn_train"][f"lift@{int(pct*100)}pct"] = lift_at_k(scores_train, y_train, pct)

    # Rolling-origin validation for forecasting-style evaluation if time column exists
    if time_col in txn_full.columns and not txn_full[time_col].isna().all():
        # use only train rows for TSS
        df_time = txn_full.loc[train_mask].dropna(subset=[time_col]).sort_values(time_col)
        # build splits
        tss = TimeSeriesSplit(n_splits=3)
        idx = np.arange(len(df_time))
        rolling_results = []
        for train_idx, val_idx in tss.split(idx):
            y_tr = df_time.iloc[train_idx][y_col].fillna(0).astype(int).values
            s_tr = df_time.iloc[train_idx]["txn_risk"].values
            y_va = df_time.iloc[val_idx][y_col].fillna(0).astype(int).values
            s_va = df_time.iloc[val_idx]["txn_risk"].values
            try:
                auc_va = roc_auc_score(y_va, s_va)
                ap_va = average_precision_score(y_va, s_va)
            except Exception:
                auc_va = ap_va = float("nan")
            rolling_results.append({"auc_va": auc_va, "prauc_va": ap_va})
        report["txn_rolling"] = rolling_results

    # Node-level card aggregation if node_scores provided
    if node_scores is not None and not node_scores.empty:
        report["node_metrics"] = {}
        # if card labels exist, compute aggregated label per card (max)
        if "card_key" in train_df.columns:
            card_labels = train_df.groupby("card_key")[y_col].max().reset_index()
            ns = node_scores.merge(card_labels, left_on="node_id", right_on="card_key", how="left")
            ns = ns.dropna(subset=[y_col])
            try:
                auc_node = roc_auc_score(ns[y_col].astype(int), ns["txn_risk"])
                ap_node = average_precision_score(ns[y_col].astype(int), ns["txn_risk"])
            except Exception:
                auc_node = ap_node = float("nan")
            report["node_metrics"]["auc"] = auc_node
            report["node_metrics"]["prauc"] = ap_node

    # Export report json
    (outdir_p / "report.json").write_text(json.dumps(report, indent=2))
    print("Evaluation complete. Report in:", outdir_p)
    return report

def build_argparser():
    p = argparse.ArgumentParser(description="FRIF Evaluation")
    p.add_argument("--train", default="eda_out/train_prepared.parquet")
    p.add_argument("--test", default="eda_out/test_prepared.parquet")
    p.add_argument("--txn_scores", default="detect_out/transaction_scores.parquet")
    p.add_argument("--node_scores", default="detect_out/node_scores.parquet")
    p.add_argument("--outdir", default="eval_out")
    return p

def run_eval_cli(args):
    train = pd.read_parquet(args.train)
    test = pd.read_parquet(args.test)
    txn = pd.read_parquet(args.txn_scores)
    node = pd.read_parquet(args.node_scores) if Path(args.node_scores).exists() else None
    return evaluate_detection(train, test, txn, node, outdir=args.outdir)

if __name__ == "__main__":
    args = build_argparser().parse_args()
    run_eval_cli(args)
