from datetime import datetime
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator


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
# Phase 5 Music Recommendations
# -------------------------

class Phase5MusicRecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_valence: float = Field(ge=-1.0, le=1.0)
    target_arousal: float = Field(ge=-1.0, le=1.0)
    mode: Literal["match", "shift"] = "match"
    top_n: StrictInt = Field(default=5, ge=1, le=50)
    valence_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    arousal_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    diversity_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    current_valence: float | None = Field(default=None, ge=-1.0, le=1.0)
    current_arousal: float | None = Field(default=None, ge=-1.0, le=1.0)

    @model_validator(mode="after")
    def validate_finite_and_weights(self) -> "Phase5MusicRecommendationRequest":
        for name in (
            "target_valence",
            "target_arousal",
            "valence_weight",
            "arousal_weight",
            "diversity_strength",
            "current_valence",
            "current_arousal",
        ):
            val = getattr(self, name)
            if val is not None and not math.isfinite(val):
                raise ValueError(f"{name} must be finite.")
        if abs((self.valence_weight + self.arousal_weight) - 1.0) > 1e-9:
            raise ValueError("valence_weight + arousal_weight must sum to 1.0.")
        return self


class Phase5RecommendedTrack(BaseModel):
    rank: int
    track_id: str
    title: str
    artist: str
    duration_seconds: float
    predicted_valence: float
    predicted_arousal: float
    valence_distance: float
    arousal_distance: float
    emotional_distance: float
    relevance_score: float
    explanation: str
    license_name: str
    license_url: str
    source_url: str
    attribution_text: str
    playback_url: str | None = None


class Phase5MusicRecommendationResponse(BaseModel):
    assessment_id: int
    status: str
    support_level: str | None
    music_recommendations_allowed: bool
    mandatory_safety_guidance: list[dict[str, Any]]
    mode: str
    target_profile: dict[str, float]
    current_profile: dict[str, float] | None = None
    weights: dict[str, float] | None = None
    diversity_strength: float | None = None
    recommendations: list[Phase5RecommendedTrack]
    limitations: list[str]
