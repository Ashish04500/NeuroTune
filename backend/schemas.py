
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class EmotionalAssessmentCreate(BaseModel):
    user_id: str = Field(min_length=1, max_length=100)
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
