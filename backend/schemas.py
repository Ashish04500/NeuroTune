from datetime import date, datetime

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator


# -------------------------
# Emotional Assessment
# -------------------------

class EmotionalAssessmentCreate(BaseModel):
    user_id: str | None = Field(default=None, max_length=100)

    @field_validator("user_id")
    @classmethod
    def reject_blank_user_id(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("user_id cannot be blank.")
        return value
    reported_mood: str = Field(min_length=1, max_length=50)
    mood_intensity: int = Field(ge=1, le=10)
    emotional_goal: str | None = Field(default=None, max_length=100)


class EmotionalAssessmentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: str
    reported_mood: str
    mood_intensity: int
    emotional_goal: str | None
    predicted_emotion: str | None
    confidence: float | None
    created_at: datetime


# -------------------------
# Music Session
# -------------------------

class MusicSessionCreate(BaseModel):
    assessment_id: int = Field(gt=0)
    track_name: str = Field(min_length=1, max_length=200)
    artist_name: str | None = Field(default=None, max_length=200)
    duration_seconds: int | None = Field(default=None, gt=0)


class MusicSessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    assessment_id: int
    track_name: str
    artist_name: str | None
    duration_seconds: int | None
    started_at: datetime
    ended_at: datetime | None


# -------------------------
# User Feedback
# -------------------------

class FeedbackCreate(BaseModel):
    session_id: int = Field(gt=0)
    rating: int = Field(ge=1, le=5)
    mood_after: str | None = Field(default=None, max_length=50)
    comments: str | None = None


class FeedbackResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: int
    rating: int
    mood_after: str | None
    comments: str | None
    created_at: datetime


# -------------------------
# Complete Assessment Workflow
# -------------------------

class CompleteAssessmentRequest(BaseModel):
    user_id: str | None = Field(default=None, max_length=100)

    @field_validator("user_id")
    @classmethod
    def reject_blank_user_id(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("user_id cannot be blank.")
        return value
    assessment_data: dict
    safety_responses: dict | None = None
    preferences: dict | None = None
    top_k: StrictInt = Field(default=5, ge=1, le=14)


class CompleteAssessmentResponse(BaseModel):
    assessment_id: int
    user_id: str
    emotional_profile: dict
    safety_assessment: dict
    recommendation_result: dict


# -------------------------
# Daily Mood Journal
# -------------------------

JournalMood = Literal["Very happy", "Good", "Okay", "Low", "Very low"]


class MoodJournalUpsert(BaseModel):
    mood: JournalMood
    note: str = Field(default="", max_length=1000)


class MoodJournalResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    entry_date: date
    mood: JournalMood
    note: str
    created_at: datetime
    updated_at: datetime
