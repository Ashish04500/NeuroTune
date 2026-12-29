# NeuroTune – Phase 5 Music Emotion & Recommendation (`ml/music_emotion`)

## 1. Module Purpose
This package implements NeuroTune's Phase 5 music emotion estimation (offline) and valence/arousal-based music ranking (online).

- **Music emotion attributes vs. user assessment**: Predicted valence and arousal describe *annotated emotional characteristics of a music track*, not a listener's psychological state, clinical risk, or mental-health diagnosis.
- **Separation from safety & clinical logic**: Safety gating, consent, and assessment workflows are owned by the backend (`backend/services/phase5_music_service.py` and `backend/ml_integration/safety_adapter.py`).

---

## 2. Data Sources
- **DEAM (Database for Emotional Analysis in Music)**: Used **offline only** for preprocessing, model training, and evaluation (`preprocessing.py`, `train.py`, `evaluate.py`, `improve.py`). Expects pre-extracted 500 ms frame-level acoustic CSVs (`;` delimited, 260 features + `frameTime`) and static song-level annotations (`valence_mean`, `valence_std`, `arousal_mean`, `arousal_std` in `[1, 9]`). DEAM audio and CSVs are **not** bundled in this repository and are **not** needed at online recommendation time.
- **SDD Pilot Data (`sdd_pilot.py`)**: Used **offline only** to extract 520 openSMILE IS13 features from external CC BY audio and run the offline `.joblib` models to produce `sdd_32_predictions.csv`. Not used during online API requests.
- **Curated Runtime Music Catalogue (`curated_catalog.py`)**: Precomputed CSV (`curated_music_catalog.csv`) containing track metadata, CC BY licensing/attribution fields, `audio_filename`, and precomputed `predicted_valence` / `predicted_arousal` in `[-1, 1]`.
- **Local Audio Files**: Stored externally under `NEUROTUNE_AUDIO_DIR` (not tracked in Git).

---

## 3. Offline Music Emotion Pipeline
```text
Configured offline DEAM data (NEUROTUNE_DEAM_FEATURES_DIR, NEUROTUNE_DEAM_ANNOTATIONS_DIR)
    ↓
Feature aggregation (260 mean + 260 population std = 520 features) & target scaling ([-1, 1])
    ↓
Deterministic 70% / 15% / 15% train / val / test split by song_id (random_state=42)
    ↓
Separate regression training per target (DummyRegressor, StandardScaler+RidgeCV, RandomForestRegressor, ExtraTreesRegressor)
    ↓
Evaluation on held-out test split (MAE, RMSE, R^2; no Pearson/CCC)
    ↓
Optional local artifact persistence (ml/models/music_emotion/*.joblib, gitignored)
```
- **Model selection**: Configured in `train.py` / `model_config.py` by lowest validation RMSE (`valence_normalized` and `arousal_normalized` trained separately).
- **Artifact status**: Model `.joblib` files and processed DEAM CSVs are gitignored and not bundled in this integration repository; prior offline experiment metrics cannot be independently reproduced here without the external DEAM dataset.

---

## 4. Online Runtime Recommendation Pipeline
```text
Backend: Completed assessment & fail-closed safety/permission gate (backend/services/phase5_music_service.py)
    ↓
Validated request (target_valence, target_arousal, weights, mode, diversity_strength, top_n)
    ↓
Curated catalogue load & audio availability filter (curated_catalog.py::resolve_curated_catalog_with_audio)
    ↓
Deterministic relevance scoring & optional greedy MMR diversity ranking (recommend.py::recommend_music)
    ↓
Enriched track metadata + relative playback_url (/api/music/tracks/{track_id}/audio)
    ↓
Backend: Authenticated audio streaming (backend/main.py)
```
- **No runtime ML model inference**: `recommend_music` does **not** load `.joblib` models or extract audio features at request time; it ranks precomputed `predicted_valence` / `predicted_arousal` values from the curated catalogue.
- **No user-history personalization**: Recommendations depend solely on the current request's explicit coordinates, weights, and `diversity_strength` (no collaborative filtering, reinforcement learning, or feedback-based retraining).

---

## 5. Recommendation Algorithm (`recommend.py`)
Given normalized target $T = (v_t, a_t) \in [-1, 1]^2$, weights $w_v, w_a \ge 0$ ($w_v + w_a = 1$), and diversity strength $\lambda \in [0, 1]$:
- **Weighted Manhattan distance**: $d = w_v |\hat{v} - v_t| + w_a |\hat{a} - a_t| \in [0, 2]$
- **Target proximity relevance (`match` mode)**: $r_{\text{target}} = \operatorname{clip}(1 - d / 2,\; 0,\; 1) \in [0, 1]$ (higher is better)
- **Direction-aware relevance (`shift` mode)**: When explicit current coordinates $C = (c_v, c_a)$ are supplied and $\|T - C\|_2 > 10^{-12}$, let $D = T - C$ and $P = S - C$ for candidate $S = (\hat{v}, \hat{a})$:
  - For $\|P\|_2 > 10^{-12}$: $\cos(\theta) = \operatorname{clip}\!\left(\frac{D \cdot P}{\|D\|_2 \|P\|_2},\; -1,\; 1\right)$ and $r_{\text{dir}} = \frac{1 + \cos(\theta)}{2} \in [0, 1]$.
  - For $\|P\|_2 \le 10^{-12}$ (candidate at $C$): neutral $r_{\text{dir}} = 0.5$.
  - Blended shift relevance ($\alpha = 0.65$ initial design hyperparameter; directional alignment uses unweighted geometric cosine similarity while $r_{\text{target}}$ uses $(w_v, w_a)$):
    $$r_{\text{shift}} = \operatorname{clip}\!\left(\alpha\, r_{\text{target}} + (1 - \alpha)\, r_{\text{dir}},\; 0,\; 1\right)$$
  - If $C$ is not provided or $\|T - C\|_2 \le 10^{-12}$, `shift` deterministically falls back to $r_{\text{target}}$.
- **Baseline sort & tie-breaking**: Deterministic `mergesort` by `(-relevance_score, +emotional_distance, +song_id)`.
- **Greedy MMR diversity** (when $\lambda > 0$, scanning top $\min(N, \max(50, 10 \cdot \text{top\_n}))$ candidates):
  $$\text{MMR}(c) = (1 - \lambda)\,r(c) + \lambda \min_{s \in S} \frac{|\hat{v}_c - \hat{v}_s| + |\hat{a}_c - \hat{a}_s|}{4}$$
  (Uses $r_{\text{target}}$ in `match` mode and $r_{\text{shift}}$ in `shift` mode.)

---

## 6. `match` vs. `shift` Modes
| Aspect | `match` mode | `shift` mode | Evidence |
| :--- | :--- | :--- | :--- |
| Target handling | Uses `target_valence`, `target_arousal` | Uses `target_valence`, `target_arousal` and optional `current_valence`, `current_arousal` | `recommend.py::recommend_music` |
| Ranking formula | Target proximity $r_{\text{target}}$ | $\alpha\, r_{\text{target}} + (1 - \alpha)\, r_{\text{dir}}$ ($\alpha = 0.65$) when $C$ is provided and $T \ne C$; else $r_{\text{target}}$ | `recommend.py::_compute_directional_alignment`, `_compute_shift_relevance` |
| Diversity | Greedy MMR with $r_{\text{target}}$ | Greedy MMR with $r_{\text{shift}}$ | `recommend.py::recommend_music` |
| Output differences | Standard target explanation | Directional explanation when active; explicit fallback note when $C$ is missing or $C = T$ | `recommend.py::_build_explanation` |

---

## 7. Configuration (Environment Variables)
All paths below are placeholders; do not commit personal machine paths or private datasets:
- `NEUROTUNE_MUSIC_CATALOG_PATH=/path/to/local/music/curated_music_catalog.csv`
- `NEUROTUNE_AUDIO_DIR=/path/to/local/audio`
- `NEUROTUNE_DEAM_FEATURES_DIR=/path/to/local/deam/features` (offline preprocessing only)
- `NEUROTUNE_DEAM_ANNOTATIONS_DIR=/path/to/local/deam/annotations` (offline preprocessing only)
- `NEUROTUNE_SDD_METADATA_DIR=/path/to/local/sdd/metadata` (offline SDD pilot only)

---

## 8. Current Limitations
- External DEAM/SDD datasets, trained `.joblib` models, and local audio files are not bundled in this repository.
- Offline model performance metrics from prior experiments are not independently reproduced in this integration repository.
- `shift` mode ranking is heuristic ($\alpha = 0.65$ is an initial design hyperparameter, not empirically optimized) and does not infer listener emotional state or establish therapeutic outcomes.
- No user-history personalization, collaborative filtering, or feedback-driven model retraining is implemented (`feedback.py` only appends JSONL records).
- The runtime curated catalogue CSV and audio files are external local resources; a clean repository checkout requires the catalogue and audio directory to be configured separately.
- Recommendations are not medical diagnoses or clinically validated therapy; public audio redistribution rights are not established.

---

## 9. Reproducibility & Commands
- **Declared dependencies (`requirements.txt`)**: `pandas`, `numpy`, `scikit-learn`, `joblib`, `pytest`, FastAPI stack.
- **Optional offline SDD extraction dependencies**: `opensmile`, `audiofile`, `soundfile`, `Pillow`, `requests`.
- **Commands present in package**:
  - `python -m pytest ml/music_emotion/tests -v`
  - `python -m ml.music_emotion.recommend --target-valence 0.35 --target-arousal -0.25 --mode match --top-n 5`
  - Offline (requires external data/artifacts): `python -m ml.music_emotion.preprocessing`, `python -m ml.music_emotion.train`, `python -m ml.music_emotion.evaluate`, `python -m ml.music_emotion.improve`, `python -m ml.music_emotion.catalog`, `python -m ml.music_emotion.curated_catalog --build`

## License & Citation
The DEAM dataset is distributed under a non-commercial research license and is not redistributed here.
> Aljanaki, A., Yang, Y.-H., & Soleymani, M. (2017). Developing a benchmark for emotional analysis of music. *PLOS ONE*, 12(3), e0173392. https://doi.org/10.1371/journal.pone.0173392

---

## 10. Recommendation Ranking Evaluation
- **Purpose**: Reproducibly evaluate `recommend_music()` algorithmic behaviour across `match` and `shift` modes, `diversity_strength`, weight configurations, and fallback rules using a deterministic 20-track synthetic catalogue (`ml/music_emotion/evaluate_recommendation.py`).
- **Synthetic catalogue disclaimer**: All tracks and coordinates are synthetic fixtures spanning all four valence/arousal quadrants; they do **not** validate clinical efficacy, therapeutic outcomes, real-user satisfaction, or external DEAM model performance.
- **Descriptive metrics**:
  - Mean weighted target emotional distance (`emotional_distance`) and independent target proximity (`clip(1 - emotional_distance / 2, 0, 1)`).
  - Mean directional alignment (`(1 + clipped_cosine(T - C, S - C)) / 2`, or `N/A` when `C == T`).
  - Normalized pairwise Euclidean emotional diversity in `[0, 1]`.
  - Ranking differences (`diff_positions`, `top1_changed`, `top_k_overlap`), determinism (3 repeated runs), and uniqueness.
- **Execution command**:
  ```powershell
  .\.venv-v3\Scripts\python.exe -m ml.music_emotion.evaluate_recommendation
  ```
- **High-level findings (from synthetic run)**:
  - `shift` altered rankings in 4 of 5 nonzero transitions (and matched `match` on `No emotional transition`); under `arousal-heavy (0.2/0.8)` weights on a positive valence shift, `match` picked an opposite-valence track (`align=0.7928`) whereas `shift` preserved directional alignment (`0.9852`).
  - Increasing `diversity_strength` from `0.0` to `1.0` increased pairwise emotional diversity (`0.2205` to `0.4617` on positive valence; `0.1505` to `0.4532` on diagonal) while reducing mean target proximity (`0.8930` to `0.7000`; `0.9160` to `0.6850`).
  - `shift` without current coordinates or with `current == target` matched `match` ordering and target proximity identically.
- **Limitations**: Synthetic coordinates only; $\alpha = 0.65$ is not empirically optimized; directional cosine is unweighted while target distance is weighted.
