# Xinxiang Cluster Interpretation & Sensitivity Analysis (P3.5)

> **Scientific & Safety Notice:** Clustering is exploratory research only, not clinical diagnosis. Cluster membership never overrides psychometric scoring or independent `DEP_09` safety flags.

## 1. Held-Out Test Cluster Profiles (`F1_raw__kmeans__k3`, `N = 3,644`)

| Cluster | Count | Share % | All-Zero % | GAD-7 Mean (Med) | PHQ-9 Mean (Med) | DEP_09 ≥ 1 % |
|---|---:|---:|---:|---|---|---:|
| `Cluster 0` | 1,106 | 30.35% | 0.00% | 2.52 (2.0) | 4.99 (5.0) | 5.79% |
| `Cluster 1` | 2,066 | 56.70% | 55.08% | 0.27 (0.0) | 0.69 (0.0) | 0.92% |
| `Cluster 2` | 472 | 12.95% | 0.00% | 7.67 (7.0) | 10.12 (9.0) | 36.44% |

- **`Cluster 1` (`56.70%`):** Predominantly low/zero responses (`55.08%` all-zero profiles). Note that `0.92%` (`19` participants) in this low-aggregate cluster still endorsed `DEP_09 >= 1`, confirming why independent safety flags must **never** be suppressed by cluster assignment.
- **`Cluster 0` (`30.35%`):** Low anxiety (`mean 2.52`) with mild depressive-leaning item endorsements (`mean 4.99`, `median 5.0`).
- **`Cluster 2` (`12.95%`):** Elevated co-occurring anxiety (`mean 7.67`) and depressive symptoms (`mean 10.12`), with `36.44%` endorsing `DEP_09 >= 1`.

## 2. All-Zero Profile Sensitivity

- All-zero profiles (`7,213 / 24,292 = 29.69%`; `1,098 / 3,644 = 30.13%` in validation) substantially inflate apparent geometric separation:
  - `F1_raw__kmeans__k2`: Full validation Silhouette `0.4367` → Non-zero subset (`N = 2,546`) `0.2681`.
  - `F1_raw__kmeans__k3`: Full validation Silhouette `0.3498` → Non-zero subset (`N = 2,546`) `0.1372`.
- **Implication:** Non-zero student symptom responses form a **continuous severity spectrum** rather than sharply separated discrete clusters.

## 3. Seen vs. Unseen 16-Item Pattern Evaluation (Validation)

- **Seen (`N = 2,610`, includes all `1,098` all-zero validation rows):** `F1_raw__kmeans__k3` Silhouette = `0.4731` (`0.5474` for `k=2`).
- **Unseen (`N = 1,034`, novel non-zero 16-item vectors):** `F1_raw__kmeans__k3` Silhouette = `0.0355` (`0.0873` for `k=2`).
- **Implication:** High aggregate Silhouette is driven by repeated low/zero patterns; novel non-zero profiles sit near cluster boundaries.

## 4. F1 vs. F2 (`DEP_09` Sensitivity) & F1 vs. F3 (Value Beyond Aggregate Scores)

- **F1 vs. F2:** K-Means assignments are highly stable when `DEP_09` is excluded (`ARI = 0.9966` at `K=2`, `0.9482` at `K=3`, `0.9872` at `K=4`). Diagonal GMM is more sensitive (`ARI = 0.7471–0.8005`).
- **F1 vs. F3:** While `F1_raw__kmeans__k3` splits `4` severity-band pairs across multiple item clusters (`ARI vs F3 = 0.4182`), its three clusters still largely order along overall symptom severity (`0.27/0.69` → `2.52/4.99` → `7.67/10.12`).
- **Deployment Recommendation:** **Do not deploy** as a clinical or recommendation decision rule. Retain strictly as an exploratory research baseline alongside P1/P2 psychometric scoring.
