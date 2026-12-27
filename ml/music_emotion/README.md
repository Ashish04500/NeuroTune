# NeuroTune – Music Emotion Recognition (`ml/music_emotion`)

Phase 5 preprocessing pipeline for the **DEAM (Database for Emotional Analysis in Music)** dataset, producing reproducible song-level acoustic features and normalized valence/arousal targets for Music Emotion Recognition (MER).

---

## 1. Dataset Structure & Expected Inputs

The pipeline reads from two local directories (not stored in or redistributed by this repository):

- **Acoustic features (`features_dir`):**
  - Configured via `--features-dir` or `NEUROTUNE_DEAM_FEATURES_DIR` (external local directory, not stored in Git).
  - Contains 1,802 semicolon-delimited (`;`) CSV files named `<song_id>.csv` (e.g., `1001.csv`).
  - Each file has 261 columns: `frameTime` (500 ms frame timestamps) and 260 low-level acoustic features.
- **Static annotations (`annotations_dir`):**
  - Configured via `--annotations-dir` or `NEUROTUNE_DEAM_ANNOTATIONS_DIR` (external local directory, not stored in Git).
  - `static_annotations_averaged_songs_1_2000.csv`
  - `static_annotations_averaged_songs_2000_2058.csv`
  - Both contain the common columns `song_id`, `valence_mean`, `valence_std`, `arousal_mean`, and `arousal_std` (with leading whitespace in some headers). Dynamic annotations are not used in this version.

---

## 2. Preprocessing Workflow

1. **Acoustic Feature Aggregation (`build_song_level_features`):**
   - Discovers all `*.csv` files and parses integer `song_id` from each filename stem.
   - Reads each `;`-delimited CSV, verifies `frameTime` exists, excludes `frameTime` from model features, and validates that all 260 acoustic columns are numeric, finite, and schema-consistent across files.
   - Aggregates each feature across all available frames using **mean** (`<feature>_mean`) and **population standard deviation** (`<feature>_std`, `ddof=0`), yielding **520** aggregated acoustic features per song.
   - Single-frame files are handled safely (`std = 0.0` with a logged warning) rather than producing `NaN`.
2. **Static Annotation Processing (`load_and_process_annotations`):**
   - Loads both static annotation CSVs, strips whitespace from column names, selects the 5 common columns, converts `song_id` (`int64`) and numeric columns (`float64`), validates against missing values, out-of-range `[1, 9]` scores, and duplicate `song_id`s, and combines them.
3. **Target Scaling:**
   - Preserves original 1–9 scale columns (`valence_mean`, `valence_std`, `arousal_mean`, `arousal_std`) and computes normalized targets in `[-1, +1]`:
     $$\text{valence\_normalized} = \frac{\text{valence\_mean} - 5}{4}, \qquad \text{arousal\_normalized} = \frac{\text{arousal\_mean} - 5}{4}$$
4. **One-to-One Join (`join_features_and_annotations`):**
   - Validates duplicate IDs and unmatched IDs on both sides (failing loudly on mismatches rather than silently dropping records) and merges on `song_id` sorted deterministically.

---

## 3. Output Files (`ml/data/processed/deam/`)

1. `deam_song_level_features.csv` — `song_id` + 520 aggregated acoustic features (`1802 × 521`).
2. `deam_static_targets.csv` — `song_id`, original 1–9 static annotation columns, `valence_normalized`, `arousal_normalized` (`1802 × 7`).
3. `deam_modeling_dataset.csv` — One-to-one joined feature + target dataset (`1802 × 527`).
4. `preprocessing_summary.json` — Counts of discovered files, processed songs, annotation records, matched/unmatched IDs, duplicates, missing/invalid values, feature/target counts, normalized target ranges, final dimensions, and warnings.

---

## 4. How to Run

### Execute Preprocessing
```powershell
.\.venv\Scripts\python.exe -m ml.music_emotion.preprocessing
```

Optional overrides: `--features-dir`, `--annotations-dir`, `--output-dir`.

### Execute Training & Model Selection (Step 2)
```powershell
.\.venv\Scripts\python.exe -m ml.music_emotion.train
```

Trains and compares four regression baselines (`dummy_mean`, `ridge` via `StandardScaler` + `RidgeCV`, `random_forest`, and `extra_trees`) on the 70% training split using only the 520 acoustic features, selects the best model per target (`valence_normalized`, `arousal_normalized`) on the 15% validation split, and saves artifacts under `ml/models/music_emotion/`.

### Execute Independent Test Evaluation (Step 2)
```powershell
.\.venv\Scripts\python.exe -m ml.music_emotion.evaluate
```

Loads the saved best models and evaluates them once on the untouched 15% test split, generating `final_evaluation.json`, `test_predictions_and_residuals.csv`, `residual_summary.json`, and PNG scatter/residual plots under `ml/models/music_emotion/evaluation/`.

### Execute Model Improvement & Feature Importance Experiments (Step 3)
```powershell
.\.venv\Scripts\python.exe -m ml.music_emotion.improve
```

Evaluates 17 candidate configurations per target across four families (`baseline`, `regularized_tree`, `ridge`, `pca_pipeline`, `feature_selection_pipeline`) using 5-fold cross-validation strictly within the 1,261-song training split and selection on the 270-song validation split (`split_song_ids.json`, `random_state=42`). Saves all artifacts under `ml/models/music_emotion/improvement/` without overwriting Step 2 baseline artifacts:
- `candidate_comparison.csv` & `cv_results.json`
- `valence_tree_feature_importance.csv` & `arousal_tree_feature_importance.csv`
- `valence_permutation_importance_val.csv` & `arousal_permutation_importance_val.csv`
- `valence_improved_model.joblib` & `arousal_improved_model.joblib`
- `improvement_training_metadata.json`, `final_improvement_evaluation.json`, and PNG comparison/scatter plots.

**Step 3 Findings & Honest Retention:**
- **Valence:** `baseline_et` (`val_r2 = 0.5123`, `cv_r2 = 0.4988 ± 0.0293`, `test_r2 = 0.4422`) was not beaten on validation RMSE/R² by regularized trees, Ridge sweeps, PCA, or `SelectKBest` pipelines (though `ridge_alpha_200` reduced the train–val $R^2$ gap from `0.4737` to `0.0942` with `val_r2 = 0.5030`). The baseline is retained.
- **Arousal:** `baseline_rf` (`val_r2 = 0.5529`, `cv_r2 = 0.5531 ± 0.0384`, `test_r2 = 0.5304`) was not beaten on validation RMSE/R² (closest: `baseline_et` at `0.5519` and `et_reg_d14_leaf4_feat05` at `0.5504`). The baseline is retained.
- **Feature Importance Limitations:** DEAM acoustic features (MFCCs, spectral flux/entropy/centroid, auditory spectrum length, logHNR) are strongly correlated. Tree and permutation importances are exploratory only and do not establish musical or psychological causation.

### Step 4: DEAM-Based Music Recommendation Engine

The standalone recommendation engine (`recommendation_config.py`, `catalog.py`, `recommend.py`, `feedback.py`) uses **predicted** valence and arousal from the retained Step 3 models (`extra_trees` for valence, `random_forest` for arousal) without using ground-truth annotation labels.

- **Catalogue Generation (`catalog.py`):**
  ```powershell
  .\.venv\Scripts\python.exe -m ml.music_emotion.catalog
  ```
  Generates `ml/data/processed/deam/deam_music_catalog.csv` (`1,802` songs) using strictly the 520 acoustic feature columns in `feature_columns.json`.

- **Ranking Formula & Modes (`recommend.py`):**
  - Given explicit normalized targets $(v_t, a_t) \in [-1, 1]^2$ and non-negative weights $w_v + w_a = 1$:
    $$d = w_v | \hat{v} - v_t | + w_a | \hat{a} - a_t |, \qquad \text{relevance} = \max\left(0, 1 - \frac{d}{2}\right) \in [0, 1]$$
  - **`match` mode:** Ranks songs closest to the requested target profile.
  - **`shift` mode:** Ranks songs toward an explicitly supplied target profile (optionally recording `current_valence`/`current_arousal` for directional explanations without inferring therapeutic targets).
  - **Diversity (`diversity_strength` $\in [0, 1]$):** Optional greedy MMR re-ranking balancing `relevance` against minimum L1 distance in predicted $(\hat{v}, \hat{a})$ space between selected songs.
  ```powershell
  .\.venv\Scripts\python.exe -m ml.music_emotion.recommend --target-valence 0.35 --target-arousal -0.25 --mode match --top-n 5 --diversity-strength 0.2
  ```

- **Feedback Interface (`feedback.py`):**
  Validates `song_id` (against `deam_music_catalog.csv`), `liked` (`bool`), `perceived_mood_before`, `perceived_mood_after`, optional `session_rating` (`1..5`), and `timestamp`, appending records to `ml/data/processed/deam/deam_music_feedback.jsonl` separately from DEAM annotations and training datasets.

- **Catalogue Limitations:** DEAM provides song IDs only (no track titles, artists, genres, or audio streams), and predicted scores reflect perceived music emotion rather than a listener's actual emotional response or clinical/therapeutic outcomes.

### Curated Playable Music Catalog & Audio Resolver (`curated_catalog.py`)

Separate from the DEAM research catalog (`deam_music_catalog.csv`), `curated_catalog.py` builds, validates, and resolves the 32 verified CC BY SDD tracks for playable pilot integration:

- **Catalog Location:** `ml/data/processed/curated_music/curated_music_catalog.csv` (generated via `.\.venv\Scripts\python.exe -m ml.music_emotion.curated_catalog --build` from `sdd_32_predictions.csv` and `sdd_32_attribution_manifest.csv`, joined strictly on `track_id`).
- **Schema:** `track_id`, `title`, `artist`, `predicted_valence`, `predicted_arousal`, `license_name`, `license_url`, `source_url`, `attribution_text`, `duration_seconds`, `audio_filename`, `is_available`.
- **Audio Directory (`NEUROTUNE_AUDIO_DIR`):** External local directory containing `<track_id>.2min.mp3` files. Never falls back to hardcoded personal paths; blocks path traversal (`..`, `/`, `\`, absolute paths) and verifies file existence.
- **Licence Enforcement:** Requires explicit CC BY licence URLs (`creativecommons.org/licenses/by/<version>`) and preserves full attribution text for UI display.
- **Focused Tests:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest ml/music_emotion/tests/test_curated_catalog.py -q
  ```

### Run Unit Tests
```powershell
python -m pytest ml/music_emotion/tests -v
```

### Dependencies & Portable Test Execution
- **Online recommendation & curated catalogue (`recommend.py`, `curated_catalog.py`)**: Only requires `pandas`, `numpy` (and `pytest` for unit tests). Set `NEUROTUNE_MUSIC_CATALOG_PATH` and `NEUROTUNE_AUDIO_DIR` when running against an external curated catalogue.
- **Offline training & evaluation (`train.py`, `evaluate.py`, `improve.py`, `catalog.py`)**: Additionally requires `scikit-learn`, `joblib`, and `matplotlib` (for plots).
- **Optional SDD audio extraction (`sdd_pilot.py`)**: Offline-only; requires `opensmile`, `audiofile`, `soundfile`, `Pillow`, and `requests`, plus `NEUROTUNE_SDD_METADATA_DIR` and `NEUROTUNE_AUDIO_DIR` (and `ml/models/music_emotion/feature_columns.json` for full 520-feature extraction). Tests in `test_sdd_pilot.py` automatically skip only the optional-dependency/artifact cases when those packages or artifacts are absent, while keeping pure unit tests active.

---

## 5. Known Limitations & Ethical / Clinical Scope

- **Perceived Emotion vs. Listener State:** DEAM annotations reflect human raters' *perceived* emotional character (valence and arousal) of a musical excerpt, **not** the listener's internal emotional state and **not** a clinically validated therapeutic outcome.
- **Summary-Level Aggregation:** Mean and standard deviation across 500 ms frames summarize global song characteristics and do not capture temporal progression within a track.
- **Scope:** This module performs data preprocessing only and does not train or serve a predictive model or alter NeuroTune's clinical/safety/recommendation logic.

---

## 6. License & Citation

The DEAM dataset is distributed under a **non-commercial research license**; raw DEAM audio, features, and annotations are **not** redistributed in this repository.

> Aljanaki, A., Yang, Y.-H., & Soleymani, M. (2017). Developing a benchmark for emotional analysis of music. *PLOS ONE*, 12(3), e0173392. https://doi.org/10.1371/journal.pone.0173392
