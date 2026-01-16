# FRIF Sentinel v2

### A Graph-Based Framework for Fraud Ring Detection and Financial Impact Forecasting

FRIF Sentinel v2 is an end-to-end, production-oriented fraud analytics pipeline that detects **coordinated fraud rings** from transactional ecosystems and forecasts their **future financial impact**. The framework combines **domain-aware graph construction**, **Graph Neural Networks (GNNs)**, **community detection**, and **dual-layer forecasting (Prophet + LightGBM)** to generate actionable risk intelligence for fraud investigation teams.

---

## 🔥 Key Highlights

✅ **Fraud ring detection** using graph learning + community extraction
✅ **Domain-Aware Temporal Affinity (DATA Kernel)** for scalable, denoised graph construction
✅ **Multi-Factor Ring Scoring (MFRS)** to prioritize rings using *risk × cohesion × burstiness*
✅ **Dual forecasting engine**

* **System-level forecasting:** Prophet
* **Ring-level forecasting:** LightGBM (30/90 day horizons)

---

## 📌 Results (FRIF-v2 Benchmark)

### Classification (Fraud Detection)

| Metric    | Score      |
| --------- | ---------- |
| ROC-AUC   | **0.9943** |
| PR-AUC    | **0.6360** |
| Precision | **0.6335** |
| Recall    | **0.9470** |
| F1 Score  | **0.7592** |
| Lift@1%   | **96.13×** |
| Lift@5%   | **19.51×** |
| Lift@10%  | **9.80×**  |
| Lift@20%  | **4.94×**  |

### Forecasting (Ring-level Fraud Loss Prediction)

| Horizon | RMSE       | MAE       | Pearson r  |
| ------- | ---------- | --------- | ---------- |
| 30-day  | 142.17     | 24.89     | 0.7014     |
| 90-day  | **408.49** | **32.13** | **0.6422** |

---

## 🧠 Method Overview

### 1️⃣ Graph Construction (DATA Kernel)

Instead of creating noisy co-occurrence graphs, FRIF Sentinel uses a **domain-aware temporal affinity kernel** that assigns meaningful weights:

* uses overlapping identifiers (device, ip, email, merchant)
* applies temporal decay to reduce weak/old overlaps
* creates a sparse weighted graph → scalable + clean

---

### 2️⃣ Detection (Hybrid Model)

Fraud scores are learned using:

* **Feature engineering + compression**

  * Autoencoders (transaction encoding)
  * PCA (identity features)
* **Supervised learning**

  * context-aware GNN (GraphSAGE)
  * calibrated probabilistic scoring

---

### 3️⃣ Fraud Ring Extraction + Ranking

* Community detection (Leiden/Louvain) extracts rings
* Rings are scored using **MFRS**

[
MFRS(R) = \mu_R (1+\gamma\rho(R))(1+\log(1+\beta Burst(R)))
]

Where:

* (\mu_R) = average fraud risk
* (\rho(R)) = ring cohesion (density)
* Burst = temporal burstiness (campaign-like behavior)

---

### 4️⃣ Forecasting (Financial Loss Prediction)

Two levels:

✅ Prophet → system-level fraud trend
✅ LightGBM → ring-level 30/90 day loss prediction

---


