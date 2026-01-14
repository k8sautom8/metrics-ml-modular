# ML Opportunities - Focused by Category & Subcategory

## Complete ML Categories & Subcategories for Metrics AI

| Category | Subcategory | Algorithm/Technique | Input Columns | Output | Benefits | Priority | Effort |
|----------|-------------|---------------------|---------------|--------|----------|----------|--------|
| **SUPERVISED** | **Classification** | **Alert Severity Classifier** | `anomaly_score`, `deviation_pct`, `mae_ensemble`, `current_value`, `baseline_value`, `metric_type`, `node_type` | `severity` (CRITICAL/WARNING/INFO) | Learn from historical alerts, reduce false positives, context-aware thresholds | ⭐⭐⭐ Medium | 2-3 weeks |
| **SUPERVISED** | **Classification** | **Node Type Classifier** | `host_cpu_mean`, `host_cpu_std`, `host_mem_mean`, `host_mem_std`, `pod_cpu_mean`, `pod_cpu_std`, `pod_mem_mean`, `pod_mem_std`, `disk_io_pattern`, `network_pattern` | `node_type` (web_server, database, worker, cache, etc.) | Automatic role discovery, better baseline comparisons, improved anomaly detection | ⭐⭐⭐⭐ High | 3-4 weeks |
| **SUPERVISED** | **Classification** | **Crisis Prediction Classifier** | `current_value`, `trend`, `rate_of_change`, `days_to_threshold`, `historical_patterns`, `metric_type` | `crisis_probability` (0-1), `crisis_imminent` (True/False) | More interpretable than regression, better alerting, incorporates multiple factors | ⭐⭐⭐ Medium | 2-3 weeks |
| **SUPERVISED** | **Classification** | **Anomaly Type Classifier** | `anomaly_features`, `metric_values`, `deviation_pattern`, `temporal_context` | `anomaly_type` (spike, drop, trend_change, noise) | Categorize anomaly types, better root cause analysis | ⭐⭐ Low | 2-3 weeks |
| **SUPERVISED** | **Regression** | **Prophet** (Current) | `ds` (timestamp), `y` (target), optional regressors | `yhat` (forecast), `yhat_lower`, `yhat_upper` (CI) | Time series forecasting with seasonality | ✅ Implemented | - |
| **SUPERVISED** | **Regression** | **ARIMA** (Current) | Time series `pd.Series` with datetime index | Forecast values + confidence intervals | Time series forecasting, handles trends | ✅ Implemented | - |
| **SUPERVISED** | **Regression** | **LSTM** (Current) | `X` (3D array: [samples, seq_len=60, features=1]), `y` (2D array) | Forecast values | Neural network for sequences | ✅ Implemented | - |
| **SUPERVISED** | **Regression** | **LightGBM** (Current) | Feature dataframe: `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `month_sin`, `month_cos`, `is_weekend`, `lag_1`, `lag_3`, `lag_6`, `lag_12`, `lag_day`, `rolling_mean_3`, `rolling_mean_6`, `rolling_mean_12`, regressors | Forecast values | Gradient boosting with feature engineering | ✅ Implemented | - |
| **SUPERVISED** | **Regression** | **Linear Trend** (Current) | `timestamp`, `value` columns | Trend forecast | Simple linear regression for disk | ✅ Implemented | - |
| **SUPERVISED** | **Regression** | **Multi-Metric Regression** | All 6 metrics: `host_cpu`, `host_mem`, `pod_cpu`, `pod_mem`, `disk_io_wait`, `net_tx_bw` | Composite system performance score | Predict system health from multiple metrics | ⭐⭐⭐ Medium | 2-3 weeks |
| **SUPERVISED** | **Regression** | **Causal Impact Analysis** | Metric time series + intervention timestamps | Impact estimate (how much did deployment affect metrics?) | Quantify impact of changes (deployments, config changes) | ⭐⭐⭐ Medium | 3-4 weeks |
| **UNSUPERVISED** | **Clustering** | **Node Clustering (K-Means)** | Multi-dimensional features: `cpu_mean`, `cpu_std`, `mem_mean`, `mem_std`, `io_pattern`, `network_pattern` | `cluster_id` (0, 1, 2, ...) | Discover hidden patterns, better anomaly detection, automatic cluster discovery | ⭐⭐⭐⭐ High | 2-3 weeks |
| **UNSUPERVISED** | **Clustering** | **Node Clustering (DBSCAN)** | Same as K-Means | `cluster_id` + `noise` label | Handles irregular clusters, identifies outliers automatically | ⭐⭐⭐ Medium | 2-3 weeks |
| **UNSUPERVISED** | **Clustering** | **Hierarchical Clustering** | Same as K-Means | Dendrogram + cluster assignments | Visualize cluster relationships, flexible cluster count | ⭐⭐ Low | 2-3 weeks |
| **UNSUPERVISED** | **Clustering** | **Metric Pattern Clustering** | Time series shape features: `pattern_shape`, `frequency`, `amplitude`, `seasonality_strength` | `pattern_type` (daily_pattern, weekly_pattern, spike_pattern, steady_pattern) | Understand metric behavior, better model selection, identify unusual patterns | ⭐⭐ Low | 2-3 weeks |
| **UNSUPERVISED** | **Dimensionality Reduction** | **PCA (Principal Component Analysis)** | All feature columns (high-dimensional) | Reduced dimensions (2-10 principal components) | Reduce complexity, visualize high-dim data, remove noise | ⭐⭐⭐ Medium | 1-2 weeks |
| **UNSUPERVISED** | **Dimensionality Reduction** | **Feature Importance (LightGBM)** | All feature columns | `feature_importance` scores (which features matter most) | Understand what drives predictions, remove noise features | ⭐⭐⭐ Medium | 1 week |
| **UNSUPERVISED** | **Dimensionality Reduction** | **t-SNE Visualization** | Multi-metric feature vectors | 2D coordinates for visualization | Visualize metric relationships, discover correlations visually | ⭐⭐ Low | 1-2 weeks |
| **UNSUPERVISED** | **Dimensionality Reduction** | **UMAP Visualization** | Multi-metric feature vectors | 2D/3D coordinates | Better than t-SNE for large datasets, preserves global structure | ⭐⭐ Low | 1-2 weeks |
| **UNSUPERVISED** | **Association** | **Apriori Algorithm** | Transaction-like data: metric co-occurrences | Association rules: `{CPU_high} → {Memory_high}` (support, confidence) | Find which metrics occur together, understand relationships | ⭐⭐⭐ Medium | 2-3 weeks |
| **UNSUPERVISED** | **Association** | **FP-Growth** | Same as Apriori | Same as Apriori (faster algorithm) | Faster than Apriori for large datasets | ⭐⭐⭐ Medium | 2-3 weeks |
| **UNSUPERVISED** | **Association** | **Sequential Pattern Mining** | Historical anomaly sequences | Sequential rules: `Disk_anomaly → Network_anomaly → CPU_anomaly` (5 min delay) | Predict cascading failures, early warning system, root cause chains | ⭐⭐⭐⭐ High | 3-4 weeks |
| **UNSUPERVISED** | **Association** | **Metric Correlation Discovery** | Time series of all metrics | Correlation matrix + rules: `CPU ↔ Memory` (0.85 correlation) | Understand metric relationships, better feature engineering, root cause analysis | ⭐⭐⭐ Medium | 2-3 weeks |
| **UNSUPERVISED** | **Anomaly Detection** | **Isolation Forest** (Current) | Feature vectors: `host_cpu_mean`, `host_cpu_std`, `host_mem_mean`, `host_mem_std`, `pod_cpu_mean`, `pod_cpu_std`, `pod_mem_mean`, `pod_mem_std`, optional temporal | `anomaly` (-1 = anomaly, 1 = normal), `anomaly_score` | Unsupervised anomaly detection, no labels needed | ✅ Implemented | - |
| **UNSUPERVISED** | **Anomaly Detection** | **Local Outlier Factor (LOF)** | Same as Isolation Forest | `outlier_score` (higher = more anomalous) | Density-based anomaly detection, better for clusters | ⭐⭐⭐ Medium | 1-2 weeks |
| **UNSUPERVISED** | **Anomaly Detection** | **One-Class SVM** | Same as Isolation Forest | `anomaly` label + `decision_score` | Learn normal boundary, flag deviations | ⭐⭐⭐ Medium | 1-2 weeks |
| **UNSUPERVISED** | **Anomaly Detection** | **Autoencoder (LSTM/Variational)** | Multi-metric sequences (time series windows) | `reconstruction_error` (high = anomaly) | Learn complex normal patterns, better for sequences | ⭐⭐⭐ Medium | 3-4 weeks |
| **UNSUPERVISED** | **Anomaly Detection** | **DBSCAN (Density-Based)** | Multi-dimensional feature vectors | `cluster_id` + `outlier` label | Clustering + anomaly detection in one step | ⭐⭐⭐ Medium | 2-3 weeks |
| **REINFORCEMENT LEARNING** | **Policy Optimization** | **Adaptive Threshold Tuning (Q-Learning)** | State: `current_thresholds`, `anomaly_rate`, `false_positive_rate`, `true_positive_rate`<br>Action: `adjust_threshold` (increase/decrease)<br>Reward: `-false_positives - missed_anomalies` | Optimized thresholds (`min_pct_deviation`, `concerning_threshold`, etc.) | Self-tuning thresholds, adapts to environment, learns from feedback | ⭐⭐⭐ Medium | 4-6 weeks |
| **REINFORCEMENT LEARNING** | **Multi-Armed Bandit** | **Model Selection Agent** | State: `metric_characteristics`, `historical_MAE_per_algorithm`<br>Action: `select_algorithm` (Prophet/ARIMA/LSTM/LightGBM)<br>Reward: `-MAE` (lower MAE = better reward) | Selected algorithm per metric/node | Optimal algorithm selection, faster training, better accuracy | ⭐⭐ Low | 3-4 weeks |
| **REINFORCEMENT LEARNING** | **Policy Gradient** | **Alert Tuning Agent** | State: `alert_config`, `alert_fatigue_rate`, `response_rate`<br>Action: `adjust_alert_rules`<br>Reward: `response_rate - alert_fatigue` | Optimized alert rules | Reduce alert fatigue, maximize response rate | ⭐⭐ Low | 4-5 weeks |

---

## Summary by Category

### **SUPERVISED LEARNING**

#### **Classification** (4 opportunities)
- ✅ **Current:** None (rule-based severity)
- 🔥 **High Priority:** Node Type Classifier
- ⭐ **Medium Priority:** Alert Severity Classifier, Crisis Prediction Classifier
- 💡 **Low Priority:** Anomaly Type Classifier

#### **Regression** (6 total, 5 implemented)
- ✅ **Current:** Prophet, ARIMA, LSTM, LightGBM, Linear Trend
- ⭐ **Medium Priority:** Multi-Metric Regression, Causal Impact Analysis

---

### **UNSUPERVISED LEARNING**

#### **Clustering** (4 opportunities)
- ✅ **Current:** Basic cluster identification (manual/heuristic)
- 🔥 **High Priority:** Node Clustering (K-Means/DBSCAN)
- 💡 **Low Priority:** Hierarchical Clustering, Metric Pattern Clustering

#### **Dimensionality Reduction** (4 opportunities)
- ✅ **Current:** None
- ⭐ **Medium Priority:** PCA, Feature Importance
- 💡 **Low Priority:** t-SNE, UMAP (visualization)

#### **Association** (4 opportunities)
- ✅ **Current:** Basic correlation in unified model
- 🔥 **High Priority:** Sequential Pattern Mining (cascading failures)
- ⭐ **Medium Priority:** Apriori/FP-Growth, Metric Correlation Discovery

#### **Anomaly Detection** (5 total, 1 implemented)
- ✅ **Current:** Isolation Forest
- ⭐ **Medium Priority:** LOF, One-Class SVM, Autoencoder, DBSCAN

---

### **REINFORCEMENT LEARNING** (3 opportunities)
- ✅ **Current:** None
- ⭐ **Medium Priority:** Adaptive Threshold Tuning
- 💡 **Low Priority:** Model Selection Agent, Alert Tuning Agent

---

## Priority Roadmap

### **Phase 1: High Priority (Biggest Impact)**
1. **Node Clustering** (Unsupervised → Clustering) - 2-3 weeks
2. **Node Type Classification** (Supervised → Classification) - 3-4 weeks
3. **Sequential Pattern Mining** (Unsupervised → Association) - 3-4 weeks

### **Phase 2: Medium Priority (Useful Improvements)**
4. **Alert Severity Classification** (Supervised → Classification) - 2-3 weeks
5. **Feature Selection** (Unsupervised → Dimensionality Reduction) - 1-2 weeks
6. **LOF/One-Class SVM** (Unsupervised → Anomaly Detection) - 1-2 weeks
7. **Metric Correlation Discovery** (Unsupervised → Association) - 2-3 weeks
8. **Adaptive Threshold Tuning** (Reinforcement Learning) - 4-6 weeks

### **Phase 3: Low Priority (Nice-to-Have)**
9. **Metric Pattern Clustering** (Unsupervised → Clustering) - 2-3 weeks
10. **Visualization (t-SNE/UMAP)** (Unsupervised → Dimensionality Reduction) - 1-2 weeks
11. **Model Selection Agent** (Reinforcement Learning) - 3-4 weeks
