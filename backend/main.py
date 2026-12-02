
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.database.db import get_db, init_db
from backend.schemas import (
    EmotionalAssessmentCreate,
    EmotionalAssessmentResponse,
)
from backend.services.emotion_service import (
    create_emotional_assessment,
    get_assessment_by_id,
    get_user_assessments,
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
