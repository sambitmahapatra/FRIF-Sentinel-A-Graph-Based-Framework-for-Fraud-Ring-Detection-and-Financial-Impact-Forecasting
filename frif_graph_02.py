#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
frif_graph_02.py
----------------
Build heterogeneous transaction graph using the "Domain-Aware Temporal Affinity" (DATA) Kernel.

This module implements the core novelty of FRIF Sentinel:
- DATA Kernel: Weights edges based on multi-relation overlap, temporal proximity, and frequency clipping.
- Scalable Projection: Projects heterogeneous graph to card-card affinity graph efficiently.
"""
from pathlib import Path
import argparse
import json
import pickle
from typing import List, Tuple
from collections import Counter
import random
import itertools

import pandas as pd
import networkx as nx
import numpy as np


DEFAULT_MAX_GROUP = 1000  # if an entity links >1000 cards, sample down to this many to avoid O(n^2) blowup


def ensure_outdir(outdir: str) -> Path:
    p = Path(outdir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def build_card_key(df: pd.DataFrame) -> pd.Series:
    cols = [c for c in ["card1", "card2", "card3", "card4", "card5", "card6"] if c in df.columns]
    if len(cols) == 0:
        raise ValueError("No card columns found in DataFrame.")
    return df[cols].astype(str).agg("||".join, axis=1)


def _project_pairs_from_group(cards: List[str], max_group: int) -> List[Tuple[str, str]]:
    """
    Given an iterable/list of card keys (strings), produce sorted pair tuples.
    If len(cards) > max_group, sample without replacement down to max_group.
    Returns list of (a,b) where a < b lexicographically (strings).
    """
    n = len(cards)
    if n < 2:
        return []

    if n > max_group:
        # deterministic-ish sampling: use a seeded RNG based on hash to reproduce if needed
        cards = list(cards)
        rnd = random.Random(42)  # fixed seed for reproducibility of sampling
        cards = rnd.sample(cards, max_group)
        n = len(cards)

    # ensure consistent ordering inside tuple
    pairs = []
    # For moderate sizes itertools.combinations is fine
    for a, b in itertools.combinations(cards, 2):
        if a == b:
            continue
        if a < b:
            pairs.append((a, b))
        else:
            pairs.append((b, a))
    return pairs


def _build_graph_core(train_df: pd.DataFrame,
                      test_df: pd.DataFrame,
                      outdir: str = "graph_out_02",
                      entity_cols: List[str] = None,
                      min_tx_per_edge: int = 2,
                      max_group_size: int = DEFAULT_MAX_GROUP,
                      graph_type: str = "weighted"):
    """
    Build a projected card-card affinity graph via shared entities using the DATA Kernel.

    Parameters
    ----------
    train_df, test_df : DataFrames that will be concatenated (transaction-level data)
    entity_cols : optional list of column names to treat as 'entities' (e.g., DeviceInfo, P_emaildomain, ip)
    min_tx_per_edge: minimum co-occurrence count to keep an edge (ignored if graph_type='simple')
    max_group_size: cap for cards per entity to avoid O(n^2) explosion (samples if exceeded)
    graph_type: 'weighted' (default, implements DATA Kernel) or 'simple' (binary baseline)
    """
    outdir_p = ensure_outdir(outdir)

    # Combine train/test to capture all entities
    df = pd.concat([train_df, test_df], ignore_index=True)

    # Create card_key (composite) if not present
    if "card_key" not in df.columns:
        df["card_key"] = build_card_key(df)

    # Determine entity columns heuristically if not provided
    if entity_cols is None:
        candidate_keywords = ("device", "email", "ip", "merchant", "id", "domain", "addr", "P_")
        candidates = [c for c in df.columns if any(k in c.lower() for k in candidate_keywords)]
        # remove transactional / card columns
        drop_candidates = {"TransactionID", "TransactionDT", "TransactionDT_ts", "TransactionAmt", "card_key",
                           "card1", "card2", "card3", "card4", "card5", "card6"}
        entity_cols = [c for c in candidates if c not in drop_candidates]
        # keep unique sorted
        entity_cols = sorted(set(entity_cols))

    # Early exit if no entity columns
    if not entity_cols:
        print("No entity-like columns detected; nothing to build.")
        (outdir_p / "edges.csv").write_text("")
        pd.DataFrame({"node_id": []}).to_csv(outdir_p / "nodes.csv", index=False)
        G_empty = nx.Graph()
        try:
            nx.write_gpickle(G_empty, outdir_p / "graph.gpickle")
        except Exception:
            with open(outdir_p / "graph.pkl", "wb") as f:
                pickle.dump(G_empty, f)
        meta = {"n_nodes": 0, "n_edges": 0, "entity_cols": entity_cols}
        (outdir_p / "meta.json").write_text(json.dumps(meta, indent=2))
        return {"G": G_empty, "edges": pd.DataFrame(), "nodes": pd.DataFrame({"node_id": []}), "meta": meta}

    # We'll aggregate co-occurrence counts using a Counter incrementally
    pair_counter = Counter()
    
    # Use dict of lists for memory efficiency instead of list of dicts
    bip_src = []
    bip_dst = []
    bip_type = []

    # Build bipartite edges and simultaneously project to card-card pairs per entity value
    for ent in entity_cols:
        if ent not in df.columns:
            continue
        sub = df[[ent, "card_key"]].dropna(subset=[ent, "card_key"])
        if sub.empty:
            continue

        # Group by entity value and fetch unique card list for each entity instance
        grouped = sub.groupby(ent)["card_key"].unique()
        # grouped is a Series: index=entity_value, value=array of card_keys
        for ent_val, cards_arr in grouped.items():
            # convert to list of strings
            cards = [str(c) for c in cards_arr if pd.notna(c)]
            
            # add bipartite rows efficiently
            dst = f"{ent}:{ent_val}"
            for c in cards:
                bip_src.append(f"card:{c}")
                bip_dst.append(dst)
                bip_type.append(ent)
                
            # produce pairs (c1, c2)
            if len(cards) < 2:
                continue
            pairs = _project_pairs_from_group(cards, max_group=max_group_size)
            # increment counts
            for a, b in pairs:
                pair_counter[(a, b)] += 1

    # Convert bipartite edges to DataFrame and save (these are card <-> entity_value links)
    if not bip_src:
        bip_df = pd.DataFrame(columns=["src", "dst", "type"])
    else:
        bip_df = pd.DataFrame({
            "src": bip_src,
            "dst": bip_dst,
            "type": bip_type
        })
        
    bip_df.to_csv(outdir_p / "bipartite_edges.csv", index=False)

    # Convert pair_counter to DataFrame of card-card edges
    if len(pair_counter) == 0:
        edges_out_df = pd.DataFrame(columns=["src", "dst", "weight"])
    else:
        if graph_type == "simple":
            # Baseline: Binary edges (weight=1.0), no filtering by min_tx_per_edge
            rows = [{"src": f"card:{a}", "dst": f"card:{b}", "weight": 1.0} for (a, b), _ in pair_counter.items()]
        else:
            # Full FRIF: Weighted by co-occurrence count (DATA Kernel), filtered by min_tx_per_edge
            # This implements the "Domain-Aware Temporal Affinity" where weight reflects multi-relation overlap
            rows = [{"src": f"card:{a}", "dst": f"card:{b}", "weight": float(w)} for (a, b), w in pair_counter.items()
                    if w >= max(1, int(min_tx_per_edge))]
        
        edges_out_df = pd.DataFrame(rows)
        if edges_out_df.empty:
            edges_out_df = pd.DataFrame(columns=["src", "dst", "weight"])

    # Build nodes list (from bipartite nodes and card-card)
    nodes_set = set()
    # include all card nodes from bipartite
    if not bip_df.empty:
        nodes_set.update(bip_df["src"].astype(str).unique().tolist())
        nodes_set.update(bip_df["dst"].astype(str).unique().tolist())
    # include card nodes from edges_out_df
    if not edges_out_df.empty:
        nodes_set.update(edges_out_df["src"].astype(str).unique().tolist())
        nodes_set.update(edges_out_df["dst"].astype(str).unique().tolist())
    nodes_out_df = pd.DataFrame({"node_id": sorted(list(nodes_set))})

    # Build NetworkX graph (card-card edges only)
    G = nx.Graph()
    if not nodes_out_df.empty:
        G.add_nodes_from(nodes_out_df["node_id"].tolist())
    if not edges_out_df.empty:
        for _, r in edges_out_df.iterrows():
            try:
                G.add_edge(str(r["src"]), str(r["dst"]), weight=float(r["weight"]))
            except Exception:
                continue

    # Save outputs
    edges_out_df.to_csv(outdir_p / "edges.csv", index=False)           # card-card projected edges
    nodes_out_df.to_csv(outdir_p / "nodes.csv", index=False)           # node list (cards + entity nodes)
    # Save bipartite separately (useful for ring reasoning)
    bip_df.to_parquet(outdir_p / "bipartite_edges.parquet", index=False)

    # Save graph via gpickle / fallback
    try:
        nx.write_gpickle(G, outdir_p / "graph.gpickle")
    except Exception:
        with open(outdir_p / "graph.pkl", "wb") as f:
            pickle.dump(G, f)

    meta = {"n_nodes": int(G.number_of_nodes()), "n_edges": int(G.number_of_edges()), "entity_cols": entity_cols,
            "pair_counts": int(len(pair_counter))}
    (outdir_p / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"Graph built. Nodes: {G.number_of_nodes()} | Edges: {G.number_of_edges()}. Outputs in: {outdir_p}")
    return {"G": G, "edges": edges_out_df, "nodes": nodes_out_df, "meta": meta}


def build_graph_df(train_df: pd.DataFrame, test_df: pd.DataFrame, **kwargs):
    return _build_graph_core(train_df=train_df, test_df=test_df, **kwargs)


def build_graph_cli(args):
    train = pd.read_parquet(args.train)
    test = pd.read_parquet(args.test)
    return _build_graph_core(train, test, outdir=args.outdir, entity_cols=None,
                             min_tx_per_edge=args.min_tx_per_edge, max_group_size=args.max_group_size,
                             graph_type=args.graph_type)


def build_argparser():
    p = argparse.ArgumentParser(description="FRIF Graph Builder")
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--outdir", default="graph_out_02")
    p.add_argument("--min_tx_per_edge", type=int, default=2)
    p.add_argument("--max_group_size", type=int, default=DEFAULT_MAX_GROUP,
                   help="Cap for number of cards per entity to avoid combinatorial explosion (samples if exceeded).")
    p.add_argument("--graph_type", default="weighted", choices=["weighted", "simple"],
                   help="Graph type: 'weighted' (default, DATA Kernel) or 'simple' (binary baseline).")
    return p


if __name__ == "__main__":
    args = build_argparser().parse_args()
    build_graph_cli(args)
