from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.auth import get_current_student, router as auth_router
from backend.database.db import get_db, init_db
from backend.database.models import Student, CompletedAssessment, SupportContact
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

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)


def student_user_id(student: Student) -> str:
    return str(student.id)


def get_owned_assessment(
    db: Session,
    assessment_id: int,
    student: Student,
):
    assessment = get_assessment_by_id(db, assessment_id)

    if assessment is None or assessment.user_id != student_user_id(student):
        raise HTTPException(status_code=404, detail="Assessment not found.")

    return assessment


def get_owned_session(
    db: Session,
    session_id: int,
    student: Student,
):
    session = get_music_session_by_id(db, session_id)

    if (
        session is None
        or session.assessment.user_id != student_user_id(student)
    ):
        raise HTTPException(status_code=404, detail="Music session not found.")

    return session


# -------------------------
# Public Root and Health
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
    student: Student = Depends(get_current_student),
):
    try:
        return create_emotional_assessment(
            db=db,
            user_id=student_user_id(student),
            reported_mood=payload.reported_mood,
            mood_intensity=payload.mood_intensity,
            emotional_goal=payload.emotional_goal,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post(
    "/api/assessments/complete",
    response_model=CompleteAssessmentResponse,
)
def complete_assessment(
    payload: CompleteAssessmentRequest,
    db: Session = Depends(get_db),
    student: Student = Depends(get_current_student),
):
    try:
        result = run_assessment_workflow(
            assessment_data=payload.assessment_data,
            safety_responses=payload.safety_responses,
            preferences=payload.preferences,
            top_k=payload.top_k,
        )

        record = CompletedAssessment(
            student_id=student.id,
            questionnaire_data=payload.assessment_data,
            emotional_profile=result["emotional_profile"],
            safety_assessment=result["safety_assessment"],
            recommendation_result=result["recommendation_result"],
        )
        db.add(record)
        db.commit()
        db.refresh(record)

        return {
            "assessment_id": record.id,
            "user_id": student_user_id(student),
            **result,
        }
    except AssessmentWorkflowError as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        db.rollback()
        raise


@app.get("/api/support-contacts/me")
def get_my_support_contacts(
    db: Session = Depends(get_db),
    student: Student = Depends(get_current_student),
):
    # These are explicitly fictional demonstration records, not real support contacts.
    demo_contacts = [
        {
            "college_id": student.college_id,
            "department_id": student.department_id,
            "contact_name": "Demonstration Department Counsellor",
            "role": "Department Counsellor",
            "email": "department.counsellor@neurotune.invalid",
            "phone": None,
        },
        {
            "college_id": student.college_id,
            "department_id": None,
            "contact_name": "Demonstration College Counsellor",
            "role": "College Counsellor",
            "email": "college.counsellor@neurotune.invalid",
            "phone": None,
        },
    ]

    for item in demo_contacts:
        query = db.query(SupportContact).filter(
            SupportContact.college_id == item["college_id"],
            SupportContact.department_id == item["department_id"],
            SupportContact.role == item["role"],
        )
        if query.first() is None:
            db.add(SupportContact(**item, is_demo=True, is_verified=False))

    db.commit()

    contacts = (
        db.query(SupportContact)
        .filter(
            SupportContact.college_id == student.college_id,
            SupportContact.is_active.is_(True),
        )
        .filter(
            (SupportContact.department_id == student.department_id)
            | (SupportContact.department_id.is_(None))
        )
        .order_by(SupportContact.department_id.is_(None))
        .all()
    )

    return {
        "college": student.college.name,
        "department": student.department.name,
        "automatic_contact_enabled": False,
        "contacts": [
            {
                "id": contact.id,
                "contact_name": contact.contact_name,
                "role": contact.role,
                "email": contact.email,
                "phone": contact.phone,
                "scope": "college" if contact.department_id is None else "department",
                "is_demo": contact.is_demo,
                "is_verified": contact.is_verified,
                "display_notice": (
                    "DEMONSTRATION CONTACT ? fictional details, not a verified support service."
                    if contact.is_demo or not contact.is_verified
                    else "Verified institutional contact."
                ),
            }
            for contact in contacts
        ],
    }


@app.get("/api/assessments/completed/{completed_assessment_id}")
def get_completed_assessment(
    completed_assessment_id: int,
    db: Session = Depends(get_db),
    student: Student = Depends(get_current_student),
):
    record = db.get(CompletedAssessment, completed_assessment_id)
    if record is None or record.student_id != student.id:
        raise HTTPException(status_code=404, detail="Assessment not found.")

    return {
        "assessment_id": record.id,
        "questionnaire_data": record.questionnaire_data,
        "emotional_profile": record.emotional_profile,
        "safety_assessment": record.safety_assessment,
        "recommendation_result": record.recommendation_result,
        "created_at": record.created_at,
    }


@app.get(
    "/api/assessments/{assessment_id}",
    response_model=EmotionalAssessmentResponse,
)
def read_assessment(
    assessment_id: int,
    db: Session = Depends(get_db),
    student: Student = Depends(get_current_student),
):
    return get_owned_assessment(db, assessment_id, student)


@app.get(
    "/api/users/{user_id}/assessments",
    response_model=list[EmotionalAssessmentResponse],
)
def read_user_assessments(
    user_id: str,
    db: Session = Depends(get_db),
    student: Student = Depends(get_current_student),
):
    authenticated_user_id = student_user_id(student)

    if user_id != authenticated_user_id:
        raise HTTPException(status_code=404, detail="User not found.")

    return get_user_assessments(db, authenticated_user_id)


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
    student: Student = Depends(get_current_student),
):
    get_owned_assessment(db, payload.assessment_id, student)

    try:
        return create_music_session(
            db=db,
            assessment_id=payload.assessment_id,
            track_name=payload.track_name,
            artist_name=payload.artist_name,
            duration_seconds=payload.duration_seconds,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get(
    "/api/sessions/{session_id}",
    response_model=MusicSessionResponse,
)
def read_session(
    session_id: int,
    db: Session = Depends(get_db),
    student: Student = Depends(get_current_student),
):
    return get_owned_session(db, session_id, student)


@app.patch(
    "/api/sessions/{session_id}/end",
    response_model=MusicSessionResponse,
)
def finish_session(
    session_id: int,
    db: Session = Depends(get_db),
    student: Student = Depends(get_current_student),
):
    get_owned_session(db, session_id, student)

    try:
        return end_music_session(db, session_id)
    except ValueError as exc:
        status_code = (
            404 if str(exc) == "Music session does not exist." else 400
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
    student: Student = Depends(get_current_student),
):
    get_owned_session(db, payload.session_id, student)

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
            404 if message == "Music session does not exist." else 400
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
    student: Student = Depends(get_current_student),
):
    get_owned_session(db, session_id, student)

    feedback = get_feedback_by_session(db, session_id)

    if feedback is None:
        raise HTTPException(
            status_code=404,
            detail="Feedback not found for this session.",
        )

    return feedback
