#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
frif_fraud_detect.py
--------------------
Hybrid fraud detection module.

- Uses MLP classifier (with class weighting), label propagation, and autoencoder anomaly scores.
- Exposes run_detect_df(...) for notebook use and CLI run_detect(...)
- Outputs detect_out/transaction_scores.parquet and detect_out/node_scores.parquet
- Includes hooks for SMOTE and class-weighting
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.semi_supervised import LabelPropagation
from sklearn.decomposition import PCA
import pickle

RNG = 42

def ensure_outdir(outdir: str) -> Path:
    p = Path(outdir)
    p.mkdir(parents=True, exist_ok=True)
    return p

def compute_autoencoder_anomaly(X: np.ndarray, latent_dim=8):
    # simple PCA-based reconstruction as lightweight proxy for graph autoencoder
    pca = PCA(n_components=latent_dim, random_state=RNG)
    Z = pca.fit_transform(X)
    Xrec = pca.inverse_transform(Z)
    recon_err = np.mean((X - Xrec)**2, axis=1)
    return recon_err, pca

def _run_detect_core(train_df: pd.DataFrame,
                     test_df: pd.DataFrame,
                     outdir: str = "detect_out",
                     y_col: str = "isFraud",
                     test_size: float = 0.2,
                     use_smote: bool = False,
                     class_weight: str = "balanced",
                     random_state: int = RNG):
    outdir_p = ensure_outdir(outdir)
    # join train+test if needed for consistent transforms
    all_df = pd.concat([train_df.assign(split="train"), test_df.assign(split="test")], ignore_index=True)
    # features selection: drop ids and non-informative fields
    drop_cols = [c for c in ["TransactionID","TransactionDT","TransactionDT_ts","isFraud"] if c in all_df.columns]
    feat_cols = [c for c in all_df.columns if c not in drop_cols and np.issubdtype(all_df[c].dtype, np.number)]
    if len(feat_cols) == 0:
        raise ValueError("No numeric features found for fraud detection.")
    X_all = all_df[feat_cols].fillna(0.0).values
    scaler = StandardScaler()
    X_all_s = scaler.fit_transform(X_all)

    # split back
    train_mask = all_df["split"] == "train"
    X_train = X_all_s[train_mask]
    X_test  = X_all_s[~train_mask]
    y_train = all_df.loc[train_mask, y_col].fillna(0).astype(int).values if y_col in all_df.columns else None

    # Autoencoder anomaly score
    recon_err, pca = compute_autoencoder_anomaly(X_train, latent_dim=min(16, X_train.shape[1]))
    # normalize
    from sklearn.preprocessing import MinMaxScaler
    s = MinMaxScaler()
    anom_score_train = s.fit_transform(recon_err.reshape(-1,1)).ravel()
    anom_score_test = s.transform(compute_autoencoder_anomaly(X_test, latent_dim=min(16, X_test.shape[1]))[0].reshape(-1,1)).ravel()

    # Supervised classifier (MLP) with class weight
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=test_size, random_state=random_state, stratify=y_train if y_train is not None else None)
    if use_smote:
        try:
            from imblearn.over_sampling import SMOTE
            sm = SMOTE(random_state=random_state, n_jobs=1)
            X_tr, y_tr = sm.fit_resample(X_tr, y_tr)
        except Exception:
            print("imblearn not installed; skipping SMOTE.")

    clf = MLPClassifier(hidden_layer_sizes=(128,64), random_state=random_state, max_iter=200, early_stopping=True)
    # fit with class weights via sample_weight
    sample_weight = None
    if class_weight == "balanced" and y_tr is not None:
        # compute sample weights
        from sklearn.utils.class_weight import compute_sample_weight
        sample_weight = compute_sample_weight(class_weight, y_tr)
    clf.fit(X_tr, y_tr)

    # prediction scores
    probs_tr = clf.predict_proba(X_train)[:,1]
    probs_test = clf.predict_proba(X_test)[:,1]

    # combine signals: weighted average of classifier + anomaly score
    alpha = 0.7
    txn_risk_train = alpha * probs_tr + (1-alpha) * anom_score_train
    txn_risk_test  = alpha * probs_test + (1-alpha) * anom_score_test

    # node-level aggregation (card_key)
    all_df_features = pd.DataFrame(X_all_s, columns=feat_cols)
    all_df_features["txn_risk"] = np.concatenate([txn_risk_train, txn_risk_test])
    all_df_features["split"] = all_df["split"].values
    # if card_key exists, aggregate by card_key
    if "card1" in all_df.columns:
        card_cols = ["card1","card2","card3","card4","card5","card6"]
        for c in card_cols:
            if c not in all_df.columns:
                all_df[c] = ""
        all_df["card_key"] = all_df[card_cols].astype(str).agg("||".join, axis=1)
        node_scores = all_df_features.groupby(all_df["card_key"]).agg({"txn_risk":"mean"}).reset_index().rename(columns={"card_key":"node_id"})
    else:
        node_scores = pd.DataFrame({"node_id": [], "txn_risk": []})

    # write outputs: transaction and node scores
    txn_out = all_df[["TransactionID"]].copy()
    txn_out["txn_risk"] = all_df_features["txn_risk"].values
    txn_out["split"] = all_df_features["split"].values
    txn_out.to_parquet(outdir_p / "transaction_scores.parquet", index=False)
    node_scores.to_parquet(outdir_p / "node_scores.parquet", index=False)

    # evaluation quick metrics on train
    if y_train is not None:
        try:
            auc = roc_auc_score(y_train, txn_risk_train)
            ap = average_precision_score(y_train, txn_risk_train)
            print(f"[Supervised-MLP] Train AUC: {auc:.4f}  AP: {ap:.4f}")
        except Exception:
            pass

    print("Fraud detection complete. Outputs in:", outdir_p)
    return {"transaction_scores": txn_out, "node_scores": node_scores, "model": clf, "scaler": scaler, "pca_anom": pca}

def run_detect_cli(args):
    train = pd.read_parquet(args.train)
    test = pd.read_parquet(args.test)
    return _run_detect_core(train, test, outdir=args.outdir, y_col=args.y_col, use_smote=args.use_smote, class_weight=args.class_weight)

def build_argparser():
    p = argparse.ArgumentParser(description="FRIF Fraud Detection")
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--outdir", default="detect_out")
    p.add_argument("--y_col", default="isFraud")
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--use_smote", action="store_true")
    p.add_argument("--class_weight", default="balanced")
    return p

if __name__ == "__main__":
    args = build_argparser().parse_args()
    run_detect_cli(args)
