# Xinxiang Clustering Model Comparison Report (P3.5)

**Experiment Version:** `1.0.0` | **Primary Seed:** `42` | **Total Execution Time:** `52.49s`

## 1. Baseline Grid Summary (`84 / 84` Succeeded, `0` Failed)

- **Algorithms:** `KMeans(n_init=10)` and `GaussianMixture(covariance_type="diag", reg_covar=1e-4, n_init=3, max_iter=300)`
- **Feature Spaces:** `F1_raw`, `F1_std`, `F2_raw`, `F2_std`, `F3_norm`, `F3_std`
- **Cluster Counts:** `K ∈ {2, 3, 4, 5, 6, 7, 8}`
- **Train Fit:** `N = 17,004` | **Validation Evaluation:** `N = 3,644` (full validation set)

### Top-Performing Configuration per Feature Space (Provisional Criteria: Converged, Min Share ≥ 2%)

*(Note: Geometric metrics are NOT directly comparable across different feature spaces.)*

| Feature Space | Algorithm | K | Val Silhouette | Non-Zero Val Silhouette | Val DBI | Val CHI | Min Share % |
|---|---|---:|---:|---:|---:|---:|---:|
| `F1_raw` | `kmeans` | 2 | 0.4367 | 0.2681 | 1.2021 | 1988.73 | 27.80% |
| `F1_std` | `kmeans` | 2 | 0.4599 | 0.3022 | 1.2143 | 1916.49 | 24.15% |
| `F2_raw` | `kmeans` | 2 | 0.4377 | 0.2701 | 1.1853 | 2030.55 | 27.77% |
| `F2_std` | `kmeans` | 2 | 0.4576 | 0.3002 | 1.1761 | 2021.31 | 24.75% |
| `F3_norm` | `kmeans` | 2 | 0.6238 | 0.5324 | 0.6469 | 5352.65 | 24.23% |
| `F3_std` | `kmeans` | 2 | 0.6222 | 0.5291 | 0.6488 | 5339.78 | 24.51% |

### Shortlisted Full-Covariance GMM (`covariance_type="full"`)

| Feature Space | K | Converged | Val Silhouette | Val BIC | Min Share % |
|---|---:|---|---:|---:|---:|
| `F1_raw` | 2 | `True` | 0.3613 | -29895.70 | 34.91% |
| `F1_std` | 2 | `True` | 0.3782 | 24633.68 | 34.63% |
| `F3_norm` | 2 | `True` | 0.4165 | 32007.07 | 49.31% |

## 2. Multi-Seed Stability (`[42, 7, 21, 100, 2026]`)

| Configuration | Min ARI | Mean ARI | Max ARI |
|---|---:|---:|---:|
| `F1_raw__kmeans__k2` | 1.0000 | 1.0000 | 1.0000 |
| `F1_std__kmeans__k2` | 0.9976 | 0.9986 | 1.0000 |
| `F2_raw__kmeans__k2` | 1.0000 | 1.0000 | 1.0000 |
| `F2_std__kmeans__k2` | 1.0000 | 1.0000 | 1.0000 |
| `F3_norm__kmeans__k2` | 1.0000 | 1.0000 | 1.0000 |
| `F3_std__kmeans__k2` | 1.0000 | 1.0000 | 1.0000 |
| `F1_raw__kmeans__k3` | 0.9995 | 0.9998 | 1.0000 |
| `F1_raw__kmeans__k4` | 0.9962 | 0.9979 | 1.0000 |
| `F2_raw__kmeans__k3` | 0.9431 | 0.9764 | 1.0000 |

## 3. Selected Model & Rationale (Finalized Before Test Evaluation)

- **Selected Model:** `F1_raw__kmeans__k3` (`KMeans(n_clusters=3, n_init=10, random_state=42)`)
- **Validation Metrics:** Silhouette `0.3498` (`0.1372` on non-zero subset), DBI `1.5721`, CHI `1477.45`, min cluster share `13.17%`, 5-seed mean ARI `0.9998`.
- **Selection Rationale:** `K=2` item clustering largely replicates the `F3` aggregate low-vs-elevated split (`ARI = 0.9707` for `F1_std k=2` vs `F3_norm k=2`). `F1_raw__kmeans__k3` satisfies all provisional stability (`mean_ari = 0.9998 ≥ 0.85`) and cluster-size (`13.17% ≥ 2%`) criteria while differentiating `4` severity-band pairs across multiple item clusters (`ARI vs F3 = 0.4182`).
- **Held-Out Test Evaluation (`N = 3,644`):**
  - Silhouette: `0.3598` (`0.1378` on non-zero subset, `N = 2,506`)
  - DBI: `1.6213`
  - CHI: `1469.26`
  - Inference time: `0.0005s`
  - Cluster sizes: `Cluster 0`: `1,106` (`30.35%`), `Cluster 1`: `2,066` (`56.70%`), `Cluster 2`: `472` (`12.95%`).
