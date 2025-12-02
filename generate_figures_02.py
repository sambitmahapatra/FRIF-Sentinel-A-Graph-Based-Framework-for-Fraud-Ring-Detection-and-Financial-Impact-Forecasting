
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from pathlib import Path

def generate_plots(outdir="eval_out_02"):
    outdir_p = Path(outdir)
    outdir_p.mkdir(parents=True, exist_ok=True)
    
    print("Loading data...")
    # Load scores and labels
    txn_scores = pd.read_parquet("detect_out_02/transaction_scores.parquet")
    train_prep = pd.read_parquet("eda_out_02/train_prepared.parquet")
    
    # Merge
    # We only care about the training set for the main performance curves usually, 
    # or we can do both. The v1 report seemed to focus on train/val.
    # Let's do the full dataset (since we ran on full data)
    
    merged = txn_scores.merge(train_prep[["TransactionID", "isFraud"]], on="TransactionID", how="inner")
    
    y_true = merged["isFraud"].fillna(0).astype(int)
    y_score = merged["txn_risk"]
    
    print(f"Data loaded. Samples: {len(merged)}, Positives: {y_true.sum()}")

    # Set style
    sns.set(style="whitegrid")

    # 1. ROC Curve
    print("Generating ROC Curve...")
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) - v2 Model')
    plt.legend(loc="lower right")
    plt.savefig(outdir_p / "roc_curve_v2.png", dpi=300)
    plt.close()

    # 2. Precision-Recall Curve
    print("Generating PR Curve...")
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    pr_auc = average_precision_score(y_true, y_score)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AP = {pr_auc:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve - v2 Model')
    plt.legend(loc="upper right")
    plt.savefig(outdir_p / "pr_curve_v2.png", dpi=300)
    plt.close()

    # 3. Lift Curve
    print("Generating Lift Curve...")
    # Create a dataframe for lift calculation
    df_lift = pd.DataFrame({'y_true': y_true, 'y_score': y_score})
    df_lift = df_lift.sort_values('y_score', ascending=False)
    
    # Binning into percentiles (1% bins)
    df_lift['bucket'] = pd.qcut(df_lift['y_score'].rank(method='first'), 100, labels=False)
    df_lift['bucket'] = 99 - df_lift['bucket'] # 0 is top 1%
    
    lift_data = df_lift.groupby('bucket').agg({'y_true': ['count', 'sum']})
    lift_data.columns = ['total', 'positives']
    lift_data['rate'] = lift_data['positives'] / lift_data['total']
    global_rate = y_true.mean()
    lift_data['lift'] = lift_data['rate'] / global_rate
    
    # Plot top 20 deciles (or percentiles)
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, 101), lift_data['lift'], marker='o', markersize=2, color='green')
    plt.axhline(y=1.0, color='r', linestyle='--')
    plt.xlabel('Percentile (1 = Top 1% Riskiest)')
    plt.ylabel('Lift')
    plt.title('Lift Curve - v2 Model')
    plt.xlim([0, 20]) # Focus on top 20%
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.savefig(outdir_p / "lift_curve_v2.png", dpi=300)
    plt.close()

    print(f"Figures saved to {outdir_p}")

if __name__ == "__main__":
    generate_plots()
