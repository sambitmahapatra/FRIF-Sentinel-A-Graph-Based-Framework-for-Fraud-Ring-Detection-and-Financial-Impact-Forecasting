#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
frif_ring_detect_02.py
----------------------
Detect fraud rings using community detection and the "Multi-Factor Ring Scoring" (MFRS) functional.

This module implements the core novelty of FRIF Sentinel:
- MFRS: Scores rings based on Fraud Probability, Structural Cohesion, and Temporal Burstiness.
"""
import argparse
from pathlib import Path
import json
import pandas as pd
import networkx as nx
import numpy as np

RNG = 42

def ensure_outdir(outdir: str) -> Path:
    p = Path(outdir)
    p.mkdir(parents=True, exist_ok=True)
    return p

def build_card_affinity(edges_csv: str):
    edges = pd.read_csv(edges_csv)
    # expects edges.csv with columns: src,dst,weight where src/dst maybe prefixed
    # filter for card-card edges
    mask = edges["src"].str.startswith("card:") & edges["dst"].str.startswith("card:")
    cc = edges[mask].copy()
    # normalize node ids
    cc["a"] = cc["src"].str.replace("card:","",regex=False)
    cc["b"] = cc["dst"].str.replace("card:","",regex=False)
    return cc[["a","b","weight"]]

def _run_ring_core(edges_csv: str, node_prefix: str="card:", outdir: str="rings_out_02", min_size: int = 3,
                   node_scores_path: str = None, score_mode: str = "default"):
    """
    Detect fraud rings and score them using MFRS.
    score_mode: 'default' (MFRS: Risk*Cohesion*Burstiness), 'risk_only', 'cohesion_only'
    """
    outdir_p = ensure_outdir(outdir)
    cc = build_card_affinity(edges_csv)
    if cc.empty:
        print("No card-card edges found.")
        return {}
    # construct graph
    G = nx.Graph()
    for _, r in cc.iterrows():
        G.add_edge(f"card:{r['a']}", f"card:{r['b']}", weight=float(r['weight']))
    # try community detection using community (python-louvain) else networkx greedy_modularity
    try:
        import community as community_louvain
        part = community_louvain.best_partition(nx.Graph(G))
        # convert to ring membership
        rings = {}
        for node, cid in part.items():
            rings.setdefault(cid, []).append(node)
    except Exception:
        # fallback
        comps = list(nx.community.greedy_modularity_communities(G, weight='weight'))
        rings = {i: list(c) for i, c in enumerate(comps)}

    # Load node scores if available (for risk-based scoring)
    node_risk_map = {}
    if node_scores_path and Path(node_scores_path).exists():
        ns = pd.read_parquet(node_scores_path)
        # assume columns node_id, txn_risk
        if "node_id" in ns.columns and "txn_risk" in ns.columns:
            node_risk_map = dict(zip(ns["node_id"], ns["txn_risk"]))

    # build ring summary
    rows = []
    membership_rows = []
    for rid, members in rings.items():
        if len(members) < min_size:
            continue
        sub = G.subgraph(members)
        cohesion = nx.density(sub)
        # burstiness proxy: variance of degrees / mean
        degs = np.array([d for _, d in sub.degree()])
        burstiness = float(np.nan_to_num(degs.std() / (degs.mean() + 1e-9)))
        
        # Mean node risk
        risks = [node_risk_map.get(n.replace("card:", ""), 0.0) for n in members]
        mean_risk = np.mean(risks) if risks else 0.0

        # Calculate final score based on mode
        # Normalize components roughly to [0,1] range or similar scale for combination
        # Cohesion is [0,1]. Risk is [0,1]. Burstiness can be > 1.
        
        if score_mode == "risk_only":
            score = mean_risk
        elif score_mode == "cohesion_only":
            score = cohesion
        else: # default: FRIF Multi-Factor Ring Scoring (MFRS)
            # S = Risk * (1 + Cohesion) * (1 + log(1+Burstiness))
            # Heuristic: Risk is primary, boosted by structure
            score = mean_risk * (1.0 + cohesion) * (1.0 + np.log1p(burstiness))

        rows.append({
            "ring_id": int(rid), 
            "size": len(members), 
            "cohesion": cohesion, 
            "burstiness": burstiness, 
            "mean_risk": mean_risk,
            "score": score,
            "members": len(members)
        })
        for n in members:
            membership_rows.append({"ring_id": int(rid), "node_id": n})
    ring_summary = pd.DataFrame(rows)
    ring_membership = pd.DataFrame(membership_rows)
    ring_summary.to_parquet(outdir_p / "ring_summary.parquet", index=False)
    ring_membership.to_parquet(outdir_p / "ring_membership.parquet", index=False)
    (outdir_p / "meta.json").write_text(json.dumps({"n_rings": int(len(ring_summary))}, indent=2))
    print("Ring detection complete. Rings:", len(ring_summary), "Outputs in:", outdir_p)
    return {"ring_summary": ring_summary, "ring_membership": ring_membership}

def build_argparser():
    p = argparse.ArgumentParser(description="FRIF Ring Detection")
    p.add_argument("--edges", default="graph_out_02/edges.csv")
    p.add_argument("--outdir", default="rings_out_02")
    p.add_argument("--min_size", type=int, default=3)
    p.add_argument("--node_scores", default=None, help="Path to node_scores.parquet for risk scoring")
    p.add_argument("--score_mode", default="default", choices=["default", "risk_only", "cohesion_only"])
    return p

if __name__ == "__main__":
    args = build_argparser().parse_args()
    _run_ring_core(args.edges, outdir=args.outdir, min_size=args.min_size, 
                   node_scores_path=args.node_scores, score_mode=args.score_mode)
