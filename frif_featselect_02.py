#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
frif_featselect.py
------------------
Feature selection & dimensionality reduction for FRIF Sentinel.

- Autoencoder / VAE for numeric feature compression
- SparseNN (L1) for feature importance
- Exposes run_featselect_df(...) and CLI run_featselect(...)
Outputs:
- feat_out/train_reduced.parquet, test_reduced.parquet
- feat_out/embeddings_train.parquet, embeddings_test.parquet
- feat_out/feature_importance.csv
"""
import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

RNG = 42
torch.manual_seed(RNG)
np.random.seed(RNG)

# --------------------------
# Simple AE and SparseNN implementations (PyTorch)
# --------------------------

class SimpleAE(nn.Module):
    def __init__(self, input_dim, latent_dim=16):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(input_dim, max(64, input_dim//2)),
            nn.ReLU(),
            nn.Linear(max(64, input_dim//2), latent_dim)
        )
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, max(64, input_dim//2)),
            nn.ReLU(),
            nn.Linear(max(64, input_dim//2), input_dim)
        )

    def forward(self, x):
        z = self.enc(x)
        xrec = self.dec(z)
        return xrec, z

class SparseNN(nn.Module):
    def __init__(self, input_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

# --------------------------
# Helpers
# --------------------------

def numeric_columns(df: pd.DataFrame) -> List[str]:
    return df.select_dtypes(include=[np.number]).columns.tolist()

def fit_ae(X: np.ndarray, latent_dim=16, epochs=20, batch_size=1024, lr=1e-3, device='cpu'):
    model = SimpleAE(X.shape[1], latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    mse = nn.MSELoss()
    model.train()
    for ep in range(epochs):
        epoch_loss = 0.0
        for (xb,) in dl:
            xb = xb.to(device)
            opt.zero_grad()
            xrec, _ = model(xb)
            loss = mse(xrec, xb)
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * xb.size(0)
    # get embeddings
    model.eval()
    with torch.no_grad():
        z = model.enc(torch.tensor(X, dtype=torch.float32).to(device)).cpu().numpy()
    return model, z

def fit_sparse_nn(X: np.ndarray, y: np.ndarray, hidden=64, epochs=10, batch_size=1024, lr=1e-3, l1_lambda=1e-3, device='cpu'):
    model = SparseNN(X.shape[1], hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    bce = nn.BCELoss()
    for ep in range(epochs):
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            preds = model(xb)
            loss = bce(preds, yb)
            # L1 on first layer weights
            l1 = 0.0
            for n, p in model.named_parameters():
                if 'net.0' in n and p.requires_grad:
                    l1 += p.abs().sum()
            loss = loss + l1_lambda * l1
            loss.backward()
            opt.step()
    # feature importance proxy: absolute incoming weights of first layer
    with torch.no_grad():
        w = model.net[0].weight.abs().sum(dim=0).cpu().numpy()
    return model, w

# --------------------------
# Core
# --------------------------

def _run_featselect_core(train_df: pd.DataFrame,
                         test_df: pd.DataFrame,
                         outdir: str = "feat_out",
                         y_col: str = "isFraud",
                         latent_dim: int = 16,
                         ae_epochs: int = 20,
                         sparse_epochs: int = 10,
                         batch_size: int = 1024,
                         lr: float = 1e-3,
                         l1_lambda: float = 1e-3,
                         enable_ae: bool = True,
                         enable_sparse_nn: bool = True,
                         device: str = "cpu"):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    # numeric columns (drop identifiers)
    drop_cols = [c for c in ["TransactionID","TransactionDT","TransactionDT_ts", "isFraud"] if c in train_df.columns]
    num_cols = [c for c in train_df.columns if c not in drop_cols and np.issubdtype(train_df[c].dtype, np.number)]
    X_tr = train_df[num_cols].fillna(0.0).values.astype(float)
    X_te = test_df[num_cols].fillna(0.0).values.astype(float)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    results = {}
    # AE
    if enable_ae and X_tr_s.shape[1] > 0:
        model, z_tr = fit_ae(X_tr_s, latent_dim=latent_dim, epochs=ae_epochs, batch_size=batch_size, lr=lr, device=device)
        _, z_te = model, None
        # get test embeddings
        import torch
        model.eval()
        with torch.no_grad():
            z_te = model.enc(torch.tensor(X_te_s, dtype=torch.float32).to(device)).cpu().numpy()
        emb_tr = pd.DataFrame(z_tr, columns=[f"AE_{i}" for i in range(z_tr.shape[1])])
        emb_te = pd.DataFrame(z_te, columns=[f"AE_{i}" for i in range(z_te.shape[1])])
        emb_tr.to_parquet(outdir / "embeddings_train.parquet", index=False)
        emb_te.to_parquet(outdir / "embeddings_test.parquet", index=False)
        results["embeddings_train"] = emb_tr
        results["embeddings_test"]  = emb_te
        # append to reduced dataset
        train_reduced = pd.concat([train_df.reset_index(drop=True), emb_tr], axis=1)
        test_reduced  = pd.concat([test_df.reset_index(drop=True), emb_te], axis=1)
    else:
        train_reduced = train_df.copy()
        test_reduced = test_df.copy()

    # SparseNN importance (requires label)
    feature_importance = None
    if enable_sparse_nn and (y_col in train_df.columns):
        y_tr = train_df[y_col].fillna(0).astype(int).values
        model_s, imp = fit_sparse_nn(X_tr_s, y_tr, hidden=64, epochs=sparse_epochs, batch_size=batch_size, lr=lr, l1_lambda=l1_lambda, device=device)
        # Map importance to num_cols
        fi = pd.Series(imp, index=num_cols).sort_values(ascending=False)
        fi.to_csv(outdir / "feature_importance.csv")
        results["feature_importance"] = fi
    else:
        # fallback: variance ranking
        if len(num_cols) > 0:
            fi = pd.Series(X_tr.var(axis=0), index=num_cols).sort_values(ascending=False)
            fi.to_csv(outdir / "feature_importance.csv")
            results["feature_importance"] = fi

    # Save reduced data
    train_reduced.to_parquet(outdir / "train_reduced.parquet", index=False)
    test_reduced.to_parquet(outdir / "test_reduced.parquet", index=False)
    print("Feature selection complete. Outputs in:", outdir)
    return results

# --------------------------
# Public API / CLI
# --------------------------

def run_featselect(args):
    train_df = pd.read_parquet(args.train)
    test_df = pd.read_parquet(args.test)
    return _run_featselect_core(train_df, test_df,
                                outdir=args.outdir,
                                y_col=args.y_col,
                                latent_dim=args.latent_dim,
                                ae_epochs=args.ae_epochs,
                                sparse_epochs=args.sparse_epochs,
                                batch_size=args.batch_size,
                                lr=args.lr,
                                l1_lambda=args.l1_lambda,
                                enable_ae=not args.disable_ae,
                                enable_sparse_nn=not args.disable_sparse,
                                device=args.device)

def build_argparser():
    p = argparse.ArgumentParser(description="FRIF Feature Selection")
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--outdir", default="feat_out")
    p.add_argument("--y_col", default="isFraud")
    p.add_argument("--latent_dim", type=int, default=16)
    p.add_argument("--ae_epochs", type=int, default=20)
    p.add_argument("--sparse_epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--l1_lambda", type=float, default=1e-3)
    p.add_argument("--disable_ae", action="store_true")
    p.add_argument("--disable_sparse", action="store_true")
    p.add_argument("--device", default="cpu")
    return p

if __name__ == "__main__":
    args = build_argparser().parse_args()
    run_featselect(args)
