
import pandas as pd
import numpy as np
import importlib
import sys
from pathlib import Path

# Add current directory to path
sys.path.append(".")

import frif_eda_02 as frif_eda
import frif_graph_02 as frif_graph
import frif_fraud_detect_02 as frif_fraud_detect
import frif_ring_detect_02 as frif_ring_detect
import frif_forecast_02 as frif_forecast
import frif_eval_02 as frif_eval

def run_pipeline():
    print("Starting FRIF Sentinel Pipeline (v2)...")
    
    # 1. Load Data
    print("\n--- Step 1: Data Loading & EDA ---")
    try:
        # Using a sample for speed if full data is too large, but user asked for "execute the project"
        # We will try to load full data but maybe sample if it fails? 
        # For now, let's assume we use the full files provided in the folder.
        train_transaction = pd.read_csv("train_transactions.csv")
        train_identity = pd.read_csv("train_identity.csv")
        test_transaction = pd.read_csv("test_transactions.csv")
        test_identity = pd.read_csv("test_identity.csv")
        
        # Run EDA
        eda_out = frif_eda.run_eda_df(
            train_transaction=train_transaction,
            train_identity=train_identity,
            test_transaction=test_transaction,
            test_identity=test_identity,
            outdir="eda_out_02",
            dt_origin="2017-12-01",
            pca_vxx=True,
            pca_idxx=True,
            corr_threshold=0.95
        )
        # Using full data as requested
        train_prep = eda_out["train_final"]
        test_prep = eda_out["test_final"]
        print("EDA Complete. Using FULL data for pipeline execution.")
        
    except Exception as e:
        print(f"EDA Failed: {e}")
        return

    # 2. Graph Construction (DATA Kernel)
    print("\n--- Step 2: Graph Construction (DATA Kernel) ---")
    # Using 'weighted' mode which implements the DATA Kernel
    graph_out = frif_graph.build_graph_df(
        train_df=train_prep,
        test_df=test_prep,
        outdir="graph_out_02",
        min_tx_per_edge=2,
        max_group_size=1000,
        graph_type="weighted"
    )
    
    # 3. Fraud Detection (Hybrid)
    print("\n--- Step 3: Fraud Detection (Hybrid) ---")
    detect_out = frif_fraud_detect._run_detect_core(
        train_df=train_prep,
        test_df=test_prep,
        outdir="detect_out_02",
        y_col="isFraud",
        use_smote=True,
        class_weight="balanced"
    )
    
    # 4. Ring Detection (MFRS)
    print("\n--- Step 4: Ring Detection (MFRS) ---")
    # Using 'default' mode which implements MFRS
    ring_out = frif_ring_detect._run_ring_core(
        edges_csv="graph_out_02/edges.csv",
        outdir="rings_out_02",
        min_size=3,
        node_scores_path="detect_out_02/node_scores.parquet",
        score_mode="default"
    )
    
    # 5. Forecasting
    print("\n--- Step 5: Forecasting ---")
    forecast_out = frif_forecast.run_forecast(
        txn_scores_path="detect_out_02/transaction_scores.parquet",
        ring_summary_path="rings_out_02/ring_summary.parquet",
        ring_membership_path="rings_out_02/ring_membership.parquet",
        train_labels_path="eda_out_02/train_prepared.parquet",
        test_labels_path="eda_out_02/test_prepared.parquet",
        outdir="forecast_out_02"
    )
    
    # 6. Evaluation
    print("\n--- Step 6: Evaluation ---")
    eval_out = frif_eval.evaluate_detection(
        train_df=train_prep,
        test_df=test_prep,
        txn_scores=pd.read_parquet("detect_out_02/transaction_scores.parquet"),
        node_scores=pd.read_parquet("detect_out_02/node_scores.parquet"),
        outdir="eval_out_02"
    )
    
    print("\nPipeline Complete. All outputs in *_02 directories.")

if __name__ == "__main__":
    run_pipeline()
