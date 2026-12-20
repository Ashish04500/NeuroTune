# NeuroTune — Feedback & Progress Dashboard Update

## Files in this update

- `frontend/src/App.jsx` — adds the authenticated Feedback & Progress page, fetches saved yoga feedback, calculates summary metrics, and adds navigation from the assessment, results, and journal screens.
- `frontend/src/App.css` — adds responsive styles for the dashboard.
- `backend/main.py` — adds `GET /api/yoga/feedback`.

## Apply the update

1. Back up your current files.
2. Replace `backend/main.py` with this package's `backend/main.py`.
3. Replace `frontend/src/App.jsx` with this package's `frontend/src/App.jsx`.
4. Replace `frontend/src/App.css` with this package's `frontend/src/App.css`.
5. Do not replace `backend/database/models.py`. The existing `YogaSessionFeedback` model already stores all fields used by the dashboard.
6. Restart the FastAPI backend and Vite frontend.

## API behavior

`GET /api/yoga/feedback` requires the same bearer token used by the existing app. It filters by the authenticated student's ID and returns their records newest first. It does not accept a student ID from the browser, so one student cannot request another student's feedback through this endpoint.

The dashboard displays:
- Count of feedback entries marked completed
- Average comfort rating (1–5)
- Average helpfulness rating (1–5)
- Percentage of feedback entries where the student would repeat the activity
- A history of submitted feedback

The existing POST endpoint and database model are retained. No database migration is needed.

## Important interpretation

These are descriptive summaries of self-reported yoga activity feedback. They are not clinical outcomes, diagnosis, recovery measures, or evidence of treatment effectiveness.

## Validation performed

- Backend Python syntax parsed successfully.
- Frontend JSX transpilation/parser check completed with zero diagnostics.
- A live API/database integration test and full Vite production build were not run in this environment. Please test with your local database and development servers.
