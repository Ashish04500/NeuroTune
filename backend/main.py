from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.database.db import get_db, init_db
from backend.schemas import (
    EmotionalAssessmentCreate,
    EmotionalAssessmentResponse,
    MusicSessionCreate,
    MusicSessionResponse,
    FeedbackCreate,
    FeedbackResponse,
    CompleteAssessmentRequest,
    CompleteAssessmentResponse,
)
from backend.services.emotion_service import (
    create_emotional_assessment,
    get_assessment_by_id,
    get_user_assessments,
)
from backend.services.music_session_service import (
    create_music_session,
    get_music_session_by_id,
    end_music_session,
)
from backend.services.feedback_service import (
    create_feedback,
    get_feedback_by_session,
)
from backend.services.assessment_workflow_service import (
    AssessmentWorkflowError,
    run_assessment_workflow,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="NeuroTune API",
    description="Backend API for personalized music therapy.",
    version="1.0.0",
    lifespan=lifespan,
)


# -------------------------
# Root and Health
# -------------------------

@app.get("/")
def root():
    return {
        "message": "Welcome to NeuroTune API",
        "status": "running",
    }


@app.get("/health")
def health_check(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        return {
            "status": "healthy",
            "database": "connected",
        }
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Database connection failed.",
        ) from exc


# -------------------------
# Emotional Assessment APIs
# -------------------------

@app.post(
    "/api/assessments",
    response_model=EmotionalAssessmentResponse,
    status_code=201,
)
def create_assessment(
    payload: EmotionalAssessmentCreate,
    db: Session = Depends(get_db),
):
    try:
        return create_emotional_assessment(
            db=db,
            user_id=payload.user_id,
            reported_mood=payload.reported_mood,
            mood_intensity=payload.mood_intensity,
            emotional_goal=payload.emotional_goal,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@app.post(
    "/api/assessments/complete",
    response_model=CompleteAssessmentResponse,
)
def complete_assessment(payload: CompleteAssessmentRequest):
    try:
        result = run_assessment_workflow(
            assessment_data=payload.assessment_data,
            safety_responses=payload.safety_responses,
            preferences=payload.preferences,
            top_k=payload.top_k,
        )
        return {
            "user_id": payload.user_id.strip(),
            **result,
        }
    except AssessmentWorkflowError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@app.get(
    "/api/assessments/{assessment_id}",
    response_model=EmotionalAssessmentResponse,
)
def read_assessment(
    assessment_id: int,
    db: Session = Depends(get_db),
):
    assessment = get_assessment_by_id(db, assessment_id)

    if assessment is None:
        raise HTTPException(
            status_code=404,
            detail="Assessment not found.",
        )

    return assessment


@app.get(
    "/api/users/{user_id}/assessments",
    response_model=list[EmotionalAssessmentResponse],
)
def read_user_assessments(
    user_id: str,
    db: Session = Depends(get_db),
):
    if not user_id.strip():
        raise HTTPException(
            status_code=400,
            detail="User ID cannot be empty.",
        )

    return get_user_assessments(db, user_id.strip())


# -------------------------
# Music Session APIs
# -------------------------

@app.post(
    "/api/sessions",
    response_model=MusicSessionResponse,
    status_code=201,
)
def create_session(
    payload: MusicSessionCreate,
    db: Session = Depends(get_db),
):
    try:
        return create_music_session(
            db=db,
            assessment_id=payload.assessment_id,
            track_name=payload.track_name,
            artist_name=payload.artist_name,
            duration_seconds=payload.duration_seconds,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@app.get(
    "/api/sessions/{session_id}",
    response_model=MusicSessionResponse,
)
def read_session(
    session_id: int,
    db: Session = Depends(get_db),
):
    session = get_music_session_by_id(db, session_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Music session not found.",
        )

    return session


@app.patch(
    "/api/sessions/{session_id}/end",
    response_model=MusicSessionResponse,
)
def finish_session(
    session_id: int,
    db: Session = Depends(get_db),
):
    try:
        return end_music_session(db, session_id)
    except ValueError as exc:
        status_code = (
            404
            if str(exc) == "Music session does not exist."
            else 400
        )

        raise HTTPException(
            status_code=status_code,
            detail=str(exc),
        ) from exc


# -------------------------
# Feedback APIs
# -------------------------

@app.post(
    "/api/feedback",
    response_model=FeedbackResponse,
    status_code=201,
)
def submit_feedback(
    payload: FeedbackCreate,
    db: Session = Depends(get_db),
):
    try:
        return create_feedback(
            db=db,
            session_id=payload.session_id,
            rating=payload.rating,
            mood_after=payload.mood_after,
            comments=payload.comments,
        )
    except ValueError as exc:
        message = str(exc)

        status_code = (
            404
            if message == "Music session does not exist."
            else 400
        )

        raise HTTPException(
            status_code=status_code,
            detail=message,
        ) from exc


@app.get(
    "/api/sessions/{session_id}/feedback",
    response_model=FeedbackResponse,
)
def read_session_feedback(
    session_id: int,
    db: Session = Depends(get_db),
):
    # Verify the session exists before looking for its feedback.
    if get_music_session_by_id(db, session_id) is None:
        raise HTTPException(
            status_code=404,
            detail="Music session not found.",
        )

    feedback = get_feedback_by_session(db, session_id)

    if feedback is None:
        raise HTTPException(
            status_code=404,
            detail="Feedback not found for this session.",
        )

    return feedback
