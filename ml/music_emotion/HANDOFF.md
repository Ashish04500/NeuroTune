# NeuroTune — Phase 5 Music Emotion & Recommendation ML Engine (`ml/music_emotion`) Handoff

## A. Module Overview
`ml/music_emotion` implements NeuroTune's Phase 5 music emotion estimation (offline) and valence/arousal-based music ranking (online):
- **Offline ML pipeline** (`preprocessing.py`, `train.py`, `evaluate.py`, `improve.py`, `catalog.py`, `sdd_pilot.py`): Aggregates 500 ms DEAM acoustic features into 520 song-level features, trains separate regression models for `valence_normalized` and `arousal_normalized`, and precomputes `predicted_valence` and `predicted_arousal` into CSV catalogues.
- **Online recommendation engine** (`recommend.py`, `curated_catalog.py`): Loads precomputed emotion coordinates from a configured catalogue, validates inputs/licences/audio availability, and ranks tracks deterministically using `match` or direction-aware `shift` scoring with optional greedy Maximal Marginal Relevance (MMR) diversity. No `.joblib` models or audio feature extraction run at request time.
- **Scope boundary**: This module does not perform user authentication, safety/consent gating, session persistence, clinical diagnosis, or frontend rendering.

---

## B. Directory Structure
| File | Responsibility |
| :--- | :--- |
| `ml/music_emotion/__init__.py` | Package init exporting `DeamPreprocessingConfig`. |
| `ml/music_emotion/recommend.py` | Online ranking engine (`recommend_music`), input validators, `match`/`shift` scoring, MMR diversity, and CLI. |
| `ml/music_emotion/curated_catalog.py` | Curated playable CSV builder/validator (`load_curated_catalog`, `resolve_curated_catalog_with_audio`, `resolve_track_audio_path`, CC BY & path-traversal checks). |
| `ml/music_emotion/catalog.py` | Offline DEAM catalogue generator (`generate_deam_music_catalog`) and loader (`load_music_catalog`). |
| `ml/music_emotion/recommendation_config.py` | `MusicRecommendationConfig` dataclass for DEAM catalogue/model defaults. |
| `ml/music_emotion/config.py` | `DeamPreprocessingConfig` dataclass and DEAM env-var constants. |
| `ml/music_emotion/model_config.py` | `MusicEmotionTrainingConfig` dataclass (520 features, 70/15/15 split, hyperparameters). |
| `ml/music_emotion/preprocessing.py` | Offline DEAM feature aggregation (260 mean + 260 std) and target normalization to `[-1, 1]`. |
| `ml/music_emotion/validation.py` | `DeamValidationError` and DEAM dataframe/schema validation helpers. |
| `ml/music_emotion/train.py` | Offline training (`DummyRegressor`, `StandardScaler`+`RidgeCV`, `RandomForestRegressor`, `ExtraTreesRegressor`). |
| `ml/music_emotion/evaluate.py` | Offline test-split evaluation (MAE, RMSE, $R^2$, residual summaries, PNG plots). |
| `ml/music_emotion/improve.py` | Offline CV/hyperparameter tuning and feature-importance analysis. |
| `ml/music_emotion/sdd_pilot.py` | Offline openSMILE IS13 audio extraction (`520` features) and SDD pilot evaluation. |
| `ml/music_emotion/feedback.py` | JSONL feedback record validation and append helper. |
| `ml/music_emotion/validate_recommendations.py` | Offline validation of ranking correctness, target sensitivity, and diversity tradeoffs. |
| `ml/music_emotion/evaluate_recommendation.py` | Reproducible synthetic evaluation comparing `match`, `shift`, diversity, weights, and fallbacks. |
| `ml/music_emotion/README.md` | Module documentation (architecture, mathematics, configuration, evaluation). |
| `ml/music_emotion/HANDOFF.md` | This teammate integration and delivery handoff document. |
| `ml/music_emotion/tests/*.py` | 8 unit/regression test modules (`test_curated_catalog.py`, `test_deam_preprocessing.py`, `test_evaluate_recommendation.py`, `test_music_emotion_improvement.py`, `test_music_emotion_modeling.py`, `test_music_recommendation.py`, `test_recommendation_validation.py`, `test_sdd_pilot.py`). |

---

## C. Runtime Dependencies
- **Mandatory online recommendation & validation**: `pandas`, `numpy` (and `pytest` for tests).
- **Offline model training & evaluation**: `scikit-learn`, `joblib`, `Pillow` (for evaluation plots).
- **Optional offline SDD audio extraction (`sdd_pilot.py` only)**: `opensmile`, `audiofile`, `soundfile`, `Pillow`, `requests`. Lazy-imported so online recommendation and unit tests run without them.

---

## D. External Resources & Environment Variables
External resources are **not** included in Git (excluded via `.gitignore` / `ml/data/.gitignore`):
- **Curated catalogue CSV** (`curated_music_catalog.csv`): Configured via `NEUROTUNE_MUSIC_CATALOG_PATH` (falls back to `ml/data/processed/curated_music/curated_music_catalog.csv`).
- **Local audio directory**: Configured via `NEUROTUNE_AUDIO_DIR` (used by `curated_catalog.py::resolve_audio_dir`).
- **Offline DEAM dataset**: Configured via `NEUROTUNE_DEAM_FEATURES_DIR` and `NEUROTUNE_DEAM_ANNOTATIONS_DIR`.
- **Offline SDD metadata**: Configured via `NEUROTUNE_SDD_METADATA_DIR`.
- **Trained `.joblib` model artifacts**: Expected under `ml/models/music_emotion/` only for offline `catalog.py`, `evaluate.py`, and `sdd_pilot.py` (not required at online recommendation time).

---

## E. Recommendation Engine Usage
```python
import pandas as pd
from ml.music_emotion.recommend import recommend_music

catalog_df = pd.DataFrame([
    {"song_id": 101, "predicted_valence": 0.36, "predicted_arousal": 0.00},
    {"song_id": 102, "predicted_valence": 0.20, "predicted_arousal": 0.12},
    {"song_id": 103, "predicted_valence": -0.60, "predicted_arousal": 0.00},
])

# MATCH mode: pure weighted target proximity
match_result = recommend_music(
    target_valence=0.20,
    target_arousal=0.00,
    mode="match",
    top_n=2,
    valence_weight=0.5,
    arousal_weight=0.5,
    diversity_strength=0.0,
    catalog_df=catalog_df,
)

# SHIFT mode: target proximity (65%) + directional alignment from current -> target (35%)
shift_result = recommend_music(
    target_valence=0.20,
    target_arousal=0.00,
    current_valence=-0.20,
    current_arousal=0.00,
    mode="shift",
    top_n=2,
    valence_weight=0.5,
    arousal_weight=0.5,
    diversity_strength=0.5,
    catalog_df=catalog_df,
)
```

---

## F. Input Contract (`recommend_music`)
All parameters are keyword-only:
- `target_valence` (`float`, required): Finite, in `[-1.0, 1.0]` (non-bool).
- `target_arousal` (`float`, required): Finite, in `[-1.0, 1.0]` (non-bool).
- `mode` (`str`, default `"match"`): `"match"` or `"shift"`.
- `top_n` (`int`, default `5`): Non-bool integer, `1 <= top_n <= len(catalog)`. Raises `ValueError` if `top_n > len(catalog)` (no automatic truncation).
- `valence_weight` (`float`, default `0.5`), `arousal_weight` (`float`, default `0.5`): Finite, `>= 0.0`, summing to `1.0` (`1e-9` tolerance).
- `diversity_strength` (`float`, default `0.0`): Finite, in `[0.0, 1.0]`.
- `current_valence` (`float | None`, default `None`), `current_arousal` (`float | None`, default `None`): Finite, in `[-1.0, 1.0]` or `None`.
- `catalog_df` (`pd.DataFrame | None`, default `None`): In-memory DataFrame with `song_id`, `predicted_valence`, `predicted_arousal`.
- `catalog_path` (`Path | None`, default `None`): CSV path used when `catalog_df` is `None`.

---

## G. Output Contract (`recommend_music`)
- **Top-level keys**: `recommendation_engine_version` (`"1.0.0"`), `mode` (`str`), `target_profile` (`{"valence": float, "arousal": float}`), `current_profile` (`dict | None`), `weights` (`{"valence_weight": float, "arousal_weight": float}`), `diversity_strength` (`float`), `top_n` (`int`), `recommendations` (`list[dict]`), `limitations` (`list[str]`).
- **Per-item keys**: `rank` (`int`), `song_id` (`int`), `label` (`"Track #<song_id>"`), `predicted_valence` (`float`), `predicted_arousal` (`float`), `valence_distance` (`float`), `arousal_distance` (`float`), `emotional_distance` (`float`), `relevance_score` (`float`), `explanation` (`str`). All floats are rounded to 4 decimal places and JSON-serializable.

---

## H. Ranking Mathematics
- **Weighted Manhattan distance**: $d = w_v |\hat{v} - v_t| + w_a |\hat{a} - a_t| \in [0, 2]$.
- **Target proximity (`match` mode)**: $r_{\text{target}} = \operatorname{clip}(1 - d/2,\; 0,\; 1) \in [0, 1]$.
- **Directional alignment (`shift` mode)**: Given $D = T - C$ and $P = S - C$:
  - Unweighted geometric cosine $\cos(\theta) = \operatorname{clip}\!\left(\frac{D \cdot P}{\|D\|_2 \|P\|_2},\; -1,\; 1\right)$ when $\|D\|_2, \|P\|_2 > 10^{-12}$, and $r_{\text{dir}} = \frac{1 + \cos(\theta)}{2} \in [0, 1]$. (Note: cosine alignment is unweighted, whereas $r_{\text{target}}$ uses $(w_v, w_a)$.)
  - Zero candidate vector ($\|P\|_2 \le 10^{-12}$): neutral $r_{\text{dir}} = 0.5$.
  - **SHIFT combination** ($\alpha = 0.65$): $r_{\text{shift}} = \operatorname{clip}(\alpha\, r_{\text{target}} + (1 - \alpha)\, r_{\text{dir}},\; 0,\; 1)$.
  - **Fallback**: Missing `current_valence` or `current_arousal`, or $\|T - C\|_2 \le 10^{-12}$ (`current == target`), falls back deterministically to $r_{\text{target}}$.
- **Deterministic tie-breaking**: `mergesort` on `(-relevance_score, +emotional_distance, +song_id)`.
- **MMR diversity** ($\lambda = \text{diversity\_strength} > 0$): Greedy selection over top $\min(N, \max(50, 10 \cdot \text{top\_n}))$ candidates maximizing $(1 - \lambda)\, r(c) + \lambda \min_{s \in S} \frac{|\hat{v}_c - \hat{v}_s| + |\hat{a}_c - \hat{a}_s|}{4}$.

---

## I. Evaluation and Validation
- **Commands**:
  - ML unit & contract tests: `.\.venv-v3\Scripts\python.exe -m pytest ml/music_emotion/tests -q -rs`
  - Synthetic evaluation script: `.\.venv-v3\Scripts\python.exe -m ml.music_emotion.evaluate_recommendation`
- **Latest verified results (Task 7)**:
  - `ml/music_emotion/tests`: **39 passed, 2 skipped** (skipped in `test_sdd_pilot.py` due to optional `audiofile` and `soundfile` not installed in `.venv-v3`).
  - `evaluate_recommendation`: `determinism=PASS`, `uniqueness=PASS` across 20 synthetic tracks and 4 experiments (MATCH vs SHIFT, diversity `0/0.5/1.0`, weight sensitivity, and fallbacks).

---

## J. Teammate Integration Contract
- **Teammate-owned inputs to supply**: Authenticated student context, server-side safety/consent permission (`music_recommendations_allowed`), validated `target_valence`/`target_arousal`, optional `current_valence`/`current_arousal`, `mode`, `weights`, `diversity_strength`, `top_n` (`<= len(playable_tracks)`), and configured `NEUROTUNE_MUSIC_CATALOG_PATH` / `NEUROTUNE_AUDIO_DIR`.
- **ML module outputs**: Ranked track IDs, distances, `relevance_score`, explanations, limitations, and validated CC BY metadata / safe relative filenames (never raw local paths).

---

## K. Known Limitations
- `SHIFT_PROXIMITY_ALPHA = 0.65` is an initial heuristic hyperparameter, not empirically optimized.
- Synthetic evaluation demonstrates algorithmic behaviour only; it is not real-user validation.
- No clinical or therapeutic efficacy is demonstrated or claimed.
- No personalized learning from user listening history or feedback is implemented.
- `shift` can produce identical rankings to `match` when nearest candidates are already directionally aligned (e.g., diagonal transitions) or when current coordinates are missing/equal to target.
- Offline DEAM model performance requires external DEAM data and is not independently reproduced in this repo.
- Runtime catalogue CSV and local audio files are external; public audio redistribution rights are unverified.

---

## L. Handoff Readiness Checklist
- **Completed ML functionality**:
  - [x] Portable DEAM preprocessing, training, evaluation, and curated catalogue loaders
  - [x] `match` and direction-aware `shift` ranking with MMR diversity and deterministic tie-breaking
  - [x] Catalogue-neutral runtime labels, explanations, and limitations
  - [x] Contract, regression, and synthetic evaluation test suites (`39 passed, 2 skipped`)
- **External resource requirements**:
  - [ ] Provide `curated_music_catalog.csv` via `NEUROTUNE_MUSIC_CATALOG_PATH`
  - [ ] Provide local `.mp3` directory via `NEUROTUNE_AUDIO_DIR`
- **Teammate-owned integration requirements**:
  - [ ] Finalize server-side `music_recommendations_allowed` safety policy
  - [ ] Verify live browser audio playback and `MusicSession` schema alignment if persistence is needed
- **Future optional improvements**:
  - [ ] Empirical tuning of `SHIFT_PROXIMITY_ALPHA` and optional weighted cosine similarity
  - [ ] Optional playlist sequencing or feedback-informed personalization
