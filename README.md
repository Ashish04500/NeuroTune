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
