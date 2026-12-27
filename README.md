# NeuroTune

An educational AI-based personalized music recommendation project designed to support emotional well-being.

## Goals
- Understand self-reported emotional states.
- Recommend music based on mood, preferences, and goals.
- Collect feedback to improve recommendations.

## Technology
- Python, FastAPI, SQLAlchemy, SQLite
- JWT authentication and Argon2 password hashing
- Scikit-learn, Pandas, Pytest

## Project Structure
- backend/: API, authentication, database, and services
- ml/: Emotion analysis, safety, and recommendation algorithms
- frontend/: Frontend workspace
- data/: Local database and datasets
- tests/: Automated tests

## Backend Setup
1. Activate the Python virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Create a root `.env` file with:
   - `JWT_SECRET_KEY` set to a locally generated random secret
   - `JWT_ALGORITHM=HS256`
   - `ACCESS_TOKEN_EXPIRE_MINUTES=60`
4. Start the API: `uvicorn backend.main:app --reload`

API documentation: http://127.0.0.1:8000/docs

## Authentication
- POST `/api/auth/register`: Register a student.
- POST `/api/auth/login`: Authenticate a student.
- GET `/api/auth/me`: Retrieve the authenticated student.

Registration includes full name, email, password, college, department, course, and academic year. Protected assessment, session, and feedback endpoints require a Bearer JWT.

## Database
SQLite database: `data/neurotune.db`. SQLAlchemy `create_all()` creates missing tables; it does not migrate existing table structures.

## Tests
Run: `python -m pytest -q`

## Disclaimer
NeuroTune is an educational emotional well-being project, not a medical diagnostic or treatment tool.

## Phase 5 Music Recommendation & Audio Integration

- **Recommendation endpoint**: `POST /api/assessments/completed/{completed_assessment_id}/music-recommendations` (JWT Bearer authenticated, enforces `CompletedAssessment.student_id == student.id`, and requires explicit server-side `music_recommendations_allowed: true`).
- **Audio streaming endpoint**: `GET /api/music/tracks/{track_id}/audio` (JWT Bearer authenticated, resolves numeric `track_id` through the validated catalogue, prevents path/symlink traversal, and supports HTTP `Range` requests with `200`/`206`/`416`).
- **Environment variables** (set in local `.env` or shell; `backend/auth.py` loads root `.env` automatically):
  - `NEUROTUNE_MUSIC_CATALOG_PATH`: Path to `curated_music_catalog.csv`
  - `NEUROTUNE_AUDIO_DIR`: Path to the local curated audio directory
- **Frontend integration**: `Phase5MusicRecommendations.jsx` extends the `Results` view, collects user-selected valence/arousal preferences, fetches recommendations, and plays audio via authenticated `fetch` -> `Blob` -> `URL.createObjectURL` with cleanup on track switch, logout, or safety suspension.
- **Offline ML vs. online ranking**: Offline DEAM regression models (`ml/music_emotion/train.py`) estimate track valence/arousal offline; online API ranking (`ml/music_emotion/recommend.py`) scores precomputed catalogue coordinates using weighted Manhattan distance and optional greedy MMR diversity (`match` and `shift` modes currently share identical ranking logic).
- **Safety & prototype limitations**:
  - Assessments without explicit server-side `music_recommendations_allowed: true` (as well as `urgent_support` or `routine_activities_suspended: true`) remain fail-closed (`safety_suspended`).
  - User-selected valence/arousal coordinates reflect music preferences, not clinical diagnoses or inferred emotional states.
  - CC BY attribution metadata (`attribution_text`, `license_name`, `license_url`, `source_url`) is displayed; local audio files are not included in Git and are not cleared for public redistribution.
  - `MusicSession` currently references `emotional_assessments.id` rather than `completed_assessments.id`, so Phase 5 playback is not yet persisted to `music_sessions`.
